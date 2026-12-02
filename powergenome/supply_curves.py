"""New-build variable resource supply curves.

A supply curve is a table with one row per candidate site, linked to a tidy
profile file by site id. Supply curves replace the JSON resource group
descriptors for new-build resources.

Supply curve columns (names are snake-cased on read):

- ``site_id`` (required): unique site identifier.
- ``region`` (required): base region the site delivers power to.
- ``capacity_mw`` (required): developable capacity. Sites with no capacity
  are dropped.
- ``profile_id`` (optional): ``site_id`` of the site's profile in the
  profile file, when it differs from ``site_id`` (several sites may share a
  profile).
- ``zone_set`` (optional): zone set the row belongs to; see the ``zone_set``
  setting.
- Cost and distance columns such as ``lcoe``, ``interconnect_annuity``,
  ``interconnect_capex_mw``, ``spur_miles``, ``tx_miles`` and
  ``offshore_spur_miles``, and any other numeric or categorical feature used
  by ``renewables_clusters`` filters, bins and groups.

The profile file is a tidy CSV or Parquet table with columns ``site_id``,
``time_index`` and ``value``, and optionally ``weather_year``.
"""

import functools
import logging
from pathlib import Path
from typing import Any, Mapping, Optional, Tuple

import duckdb
import numpy as np
import pandas as pd

from powergenome.existing_profiles import choose_zone_set
from powergenome.resource_clusters import ResourceGroup, Table
from powergenome.util import snake_case_col
from powergenome.variable_resources import NewBuildEntry, resolve_data_path

logger = logging.getLogger(__name__)

SUPPLY_CURVE_REQUIRED = ("site_id", "region", "capacity_mw")
PROFILE_REQUIRED = ("site_id", "time_index", "value")


class SupplyCurveGroup(ResourceGroup):
    """
    A resource group built from a supply curve and a profile file.

    Clustering, caching and site profiles use the same code as JSON resource
    groups. :attr:`site_map` maps `site_id` to the profile file's `site_id`,
    or is `None` when they are the same.
    """

    def __init__(
        self,
        group: Mapping[str, Any],
        metadata: pd.DataFrame,
        site_map: Optional[pd.Series] = None,
    ) -> None:
        super().__init__(dict(group), metadata=metadata)
        self.site_map = site_map


def _read_table(path: Path) -> pd.DataFrame:
    table = Table(path=path)
    return table.read(cache=False)


def _profile_columns(path: Path) -> list:
    suffix = path.suffix.lower()
    if suffix not in (".csv", ".parquet"):
        raise ValueError(f"Unsupported profile file type: {suffix} ({path})")
    reader = "read_parquet" if suffix == ".parquet" else "read_csv_auto"
    literal = "'" + str(path).replace("'", "''") + "'"
    with duckdb.connect(":memory:") as con:
        rows = con.execute(f"DESCRIBE SELECT * FROM {reader}({literal})").fetchall()
    return [r[0] for r in rows]


def prepare_supply_curve(
    df: pd.DataFrame, zone_set: Optional[str] = None, path: Any = "supply curve"
) -> Tuple[pd.DataFrame, Optional[pd.Series]]:
    """
    Validate a supply curve and shape it for site clustering.

    Returns the sites with capacity, with `cpa_id` and `id` columns equal to
    `site_id`, and the site map from `profile_id` if the table has one.

    Examples
    --------
    >>> df = pd.DataFrame({
    ...     'Site ID': [1, 2, 3], 'region': ['a', 'a', 'b'],
    ...     'capacity_mw': [5.0, 0.0, 2.0], 'profile_id': [10, 10, 11],
    ... })
    >>> data, site_map = prepare_supply_curve(df)
    >>> data[['cpa_id', 'region', 'capacity_mw']].to_dict('list')
    {'cpa_id': [1, 3], 'region': ['a', 'b'], 'capacity_mw': [5.0, 2.0]}
    >>> site_map.to_dict()
    {1: 10, 3: 11}
    """
    df = df.copy()
    df.columns = snake_case_col(df.columns)
    absent = [c for c in SUPPLY_CURVE_REQUIRED if c not in df.columns]
    if absent:
        raise ValueError(
            f"Supply curve {path} is missing columns {absent}; it needs "
            f"{list(SUPPLY_CURVE_REQUIRED)}"
        )
    if "zone_set" in df.columns:
        selected = choose_zone_set(
            df["zone_set"].dropna().unique(), zone_set, f"Supply curve {path}"
        )
        if selected is not None:
            df = df.loc[df["zone_set"].astype(str) == selected]
    if df["site_id"].isna().any() or df["region"].isna().any():
        raise ValueError(f"Supply curve {path} has sites without site_id or region")
    duplicated = df.loc[df["site_id"].duplicated(), "site_id"].unique().tolist()
    if duplicated:
        raise ValueError(
            f"Supply curve {path} repeats site_id {duplicated[:10]}"
            + (" (within one zone set)" if "zone_set" in df.columns else "")
        )
    capacity = pd.to_numeric(df["capacity_mw"], errors="coerce")
    if not np.isfinite(capacity.to_numpy(dtype=float)).all() or (capacity < 0).any():
        raise ValueError(
            f"Supply curve {path} capacity_mw must be finite and non-negative"
        )
    df["capacity_mw"] = capacity
    df = df.loc[df["capacity_mw"] > 0].reset_index(drop=True)
    df["cpa_id"] = df["site_id"]
    df["id"] = df["site_id"]
    site_map = None
    if "profile_id" in df.columns:
        if df["profile_id"].isna().any():
            raise ValueError(f"Supply curve {path} has sites without a profile_id")
        site_map = df.set_index("cpa_id")["profile_id"]
    return df, site_map


@functools.lru_cache(maxsize=16)
def _load(
    supply_curve: str,
    supply_curve_mtime: float,
    profiles: str,
    cluster_keys: Tuple[Tuple[str, Any], ...],
    zone_set: Optional[str],
) -> SupplyCurveGroup:
    profile_path = Path(profiles)
    columns = _profile_columns(profile_path)
    absent = [c for c in PROFILE_REQUIRED if c not in columns]
    if absent:
        raise ValueError(
            f"Supply curve profile file {profile_path} is missing columns {absent}; "
            f"it needs {list(PROFILE_REQUIRED)} and may have 'weather_year'"
        )
    path = Path(supply_curve)
    data, site_map = prepare_supply_curve(_read_table(path), zone_set, path)
    group = {
        **dict(cluster_keys),
        "existing": False,
        "metadata": str(path),
        "profiles": str(profile_path),
    }
    return SupplyCurveGroup(group, data, site_map)


def load_supply_curve(
    entry: NewBuildEntry, settings: Optional[Mapping] = None
) -> SupplyCurveGroup:
    """
    Load the supply curve and profile file of a new-build registry entry.

    Paths resolve as described in
    :func:`powergenome.variable_resources.resolve_data_path`. The result is
    cached while the supply curve file is unchanged; callers must not modify
    its metadata in place.
    """
    if entry.supply_curve is None or entry.profiles is None:
        raise ValueError(
            f"New-build entry of variable resource '{entry.resource}' has no "
            "supply curve"
        )
    settings = settings or {}
    supply_curve = resolve_data_path(
        entry.supply_curve, entry.resource, entry.base_dir, settings
    )
    profiles = resolve_data_path(
        entry.profiles, entry.resource, entry.base_dir, settings
    )
    zone_set = settings.get("zone_set")
    return _load(
        str(supply_curve),
        supply_curve.stat().st_mtime,
        str(profiles),
        tuple(sorted(entry.cluster_keys.items())),
        None if zone_set is None else str(zone_set),
    )
