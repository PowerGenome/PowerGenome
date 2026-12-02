"""Existing variable resource profiles, one profile per region.

A profile file is a tidy CSV or Parquet table with columns ``region``,
``time_index`` and ``value``, plus optional ``zone_set`` and ``weather_year``
columns. ``zone_set`` lets one file hold several region definitions that may
reuse region names; the ``zone_set`` setting selects one of them.
"""

import logging
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Tuple, Union

import duckdb
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = ("region", "time_index", "value")


def _source(path: Path) -> str:
    literal = "'" + str(path).replace("'", "''") + "'"
    if path.suffix.lower() == ".parquet":
        return f"read_parquet({literal})"
    if path.suffix.lower() == ".csv":
        return f"read_csv_auto({literal})"
    raise ValueError(f"Unsupported profile file type: {path.suffix} ({path})")


def choose_zone_set(
    available: Iterable, zone_set: Optional[str], path
) -> Optional[str]:
    """
    Pick the zone set to use from the zone sets a file holds.

    Examples
    --------
    >>> choose_zone_set(['z134'], None, 'f')
    'z134'
    >>> choose_zone_set(['z134', 'z90'], 'z90', 'f')
    'z90'
    """
    available = sorted({str(z) for z in available})
    if zone_set is None:
        if len(available) > 1:
            raise ValueError(
                f"{path} holds zone sets {available}. Set 'zone_set' to choose one."
            )
        return available[0] if available else None
    if str(zone_set) not in available:
        raise ValueError(
            f"zone_set '{zone_set}' is not in {path}; it holds {available}"
        )
    return str(zone_set)


def _as_years(weather_year) -> Optional[List[int]]:
    if weather_year is None:
        return None
    return (
        list(weather_year)
        if isinstance(weather_year, (list, tuple))
        else [weather_year]
    )


def read_region_profiles(
    path: Union[str, Path],
    regions: Iterable[str],
    zone_set: Optional[str] = None,
    weather_year: Optional[Union[int, List[int]]] = None,
) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """
    Read the profiles of `regions` from a tidy existing-profile file.

    Parameters
    ----------
    path
        Tidy CSV or Parquet file.
    regions
        Base regions to read.
    zone_set
        Zone set whose rows to use. Required when the file holds more than one
        zone set; ignored when the file has no `zone_set` column.
    weather_year
        Weather year or years to use. Several years are joined in order into
        one series. If `None`, every year in the file is used.

    Returns
    -------
    profiles
        One column per region with a complete profile, in the order given.
    missing
        Regions without a complete profile, mapped to the reason.

    Raises
    ------
    ValueError
        The file lacks required columns, `zone_set` is needed or not in the
        file, a requested weather year is not in the file, or the file has
        duplicate times or non-finite values.

    Examples
    --------
    >>> import tempfile
    >>> df = pd.DataFrame({
    ...     'zone_set': ['z1'] * 4 + ['z2'] * 2,
    ...     'region': ['a', 'a', 'b', 'b', 'a', 'a'],
    ...     'time_index': [1, 2, 1, 2, 1, 2],
    ...     'value': [0.1, 0.2, 0.3, 0.4, 0.9, 0.9],
    ... })
    >>> with tempfile.TemporaryDirectory() as d:
    ...     p = Path(d) / 'profiles.parquet'
    ...     df.to_parquet(p)
    ...     profiles, missing = read_region_profiles(p, ['a', 'c'], zone_set='z1')
    >>> profiles['a'].tolist()
    [0.1, 0.2]
    >>> missing
    {'c': 'No profile rows'}
    """
    path = Path(path)
    regions = [str(r) for r in dict.fromkeys(regions)]
    source = _source(path)
    with duckdb.connect(":memory:") as con:
        columns = [
            r[0] for r in con.execute(f"DESCRIBE SELECT * FROM {source}").fetchall()
        ]
        absent = [c for c in REQUIRED_COLUMNS if c not in columns]
        if absent:
            raise ValueError(
                f"Existing profile file {path} is missing columns {absent}; it needs "
                f"{list(REQUIRED_COLUMNS)} and may have 'zone_set' and 'weather_year'"
            )
        where = []
        params: list = []
        if "zone_set" in columns:
            available = [
                r[0]
                for r in con.execute(
                    f"SELECT DISTINCT zone_set FROM {source}"
                ).fetchall()
            ]
            selected = choose_zone_set(
                available, zone_set, f"Existing profile file {path}"
            )
            if selected is not None:
                where.append("CAST(zone_set AS VARCHAR) = ?")
                params.append(selected)
        has_year = "weather_year" in columns
        years = _as_years(weather_year)
        if years is not None:
            if not has_year:
                raise ValueError(
                    f"weather_year filtering requires a 'weather_year' column in {path}"
                )
            available_years = {
                int(r[0])
                for r in con.execute(
                    f"SELECT DISTINCT weather_year FROM {source}"
                ).fetchall()
                if r[0] is not None
            }
            missing_years = sorted(set(years) - available_years)
            if missing_years:
                raise ValueError(
                    f"Requested weather years {missing_years} are not available in "
                    f"{path}; it holds {sorted(available_years)}"
                )
            where.append(f"weather_year IN ({', '.join('?' for _ in years)})")
            params.extend(int(y) for y in years)
        con.register("requested_regions", pd.DataFrame({"region": regions}))
        where.append(
            "CAST(region AS VARCHAR) IN (SELECT region FROM requested_regions)"
        )
        year_col = "weather_year" if has_year else "0"
        df = con.execute(
            f"SELECT CAST(region AS VARCHAR) AS region, {year_col} AS weather_year, "
            "time_index, CAST(value AS DOUBLE) AS value "
            f"FROM {source} WHERE {' AND '.join(where)}",
            params,
        ).df()

    if df[["weather_year", "time_index"]].isna().any().any():
        raise ValueError(f"Profile times and weather years must be non-null in {path}")
    if not np.isfinite(df["value"].to_numpy()).all():
        raise ValueError(f"Profile values must be finite in {path}")
    if df.duplicated(["region", "weather_year", "time_index"]).any():
        raise ValueError(
            f"Duplicate profile time indices for a region and weather year in {path}"
        )

    # Every region must cover the same, contiguous hours in each year.
    # Every region must cover the same contiguous hours in each year. Years
    # are joined in the requested order, or in ascending order.
    axis = df.groupby("weather_year")["time_index"].agg(["min", "max"])
    year_order = years if years is not None else sorted(axis.index)
    profiles: Dict[str, np.ndarray] = {}
    missing: Dict[str, str] = {}
    by_region = dict(tuple(df.groupby("region", sort=False)))
    for region in regions:
        rows = by_region.get(region)
        if rows is None:
            missing[region] = "No profile rows"
            continue
        by_year = dict(tuple(rows.groupby("weather_year")))
        complete = set(by_year) == set(year_order) and all(
            len(by_year[y]) == axis.at[y, "max"] - axis.at[y, "min"] + 1
            for y in year_order
        )
        if not complete:
            missing[region] = "Incomplete hourly profile coverage"
            continue
        profiles[region] = np.concatenate(
            [
                by_year[y].sort_values("time_index")["value"].to_numpy()
                for y in year_order
            ]
        )
    wide = pd.DataFrame(profiles, columns=[r for r in regions if r in profiles])
    return wide, missing


def fleet_weights(
    units: Optional[pd.DataFrame],
    regions: Iterable[str],
    capacity_col: str = "capacity_mw",
    region_col: str = "region",
) -> Optional[pd.Series]:
    """
    Capacity of a cluster's units in each base region.

    Operating units are used when the table says which units operate and any
    of them have capacity; otherwise all units are used. Returns `None` when
    there is no unit capacity to weight by.

    Examples
    --------
    >>> units = pd.DataFrame({
    ...     'region': ['a', 'a', 'b', 'c'],
    ...     'capacity_mw': [10, 30, 20, 5],
    ...     'operating': [True, True, True, False],
    ... })
    >>> fleet_weights(units, ['a', 'b', 'c']).to_dict()
    {'a': 40.0, 'b': 20.0, 'c': 0.0}
    """
    if units is None or units.empty or region_col not in units:
        return None
    regions = [str(r) for r in regions]
    units = units.assign(**{region_col: units[region_col].astype(str)})
    units = units.loc[units[region_col].isin(regions)]
    capacity = pd.to_numeric(units[capacity_col], errors="coerce").fillna(0)
    if "operating" in units:
        operating = units["operating"].fillna(False).astype(bool)
        if capacity[operating].sum() > 0:
            capacity = capacity.where(operating, 0)
    weights = (
        capacity.groupby(units[region_col]).sum().reindex(regions, fill_value=0)
    ).astype(float)
    if weights.sum() <= 0:
        return None
    return weights


def weighted_profile(
    profiles: pd.DataFrame, weights: Mapping[str, float]
) -> Tuple[np.ndarray, float]:
    """
    Capacity-weighted average of region profiles.

    Weight on regions without a profile counts as full availability (1.0).

    Returns
    -------
    profile
        The weighted profile.
    missing_share
        Fraction of the weight on regions without a profile.

    Examples
    --------
    >>> profiles = pd.DataFrame({'a': [0.0, 0.5], 'b': [1.0, 0.5]})
    >>> p, share = weighted_profile(profiles, {'a': 3, 'b': 1})
    >>> p.tolist(), share
    ([0.25, 0.5], 0.0)
    >>> p, share = weighted_profile(profiles, {'a': 1, 'c': 1})
    >>> p.tolist(), share
    ([0.5, 0.75], 0.5)
    """
    weights = {str(k): float(v) for k, v in weights.items() if v and v > 0}
    total = sum(weights.values())
    if total <= 0:
        raise ValueError("Profile weights must have a positive total")
    present = [r for r in weights if r in profiles.columns]
    if not present:
        raise ValueError("None of the weighted regions has a profile")
    hours = len(profiles)
    profile = np.zeros(hours)
    for region in present:
        profile += profiles[region].to_numpy(dtype=float) * weights[region]
    missing_weight = total - sum(weights[r] for r in present)
    profile += missing_weight
    return profile / total, missing_weight / total
