"""
Transmission constraints between regions and line distance
"""

import itertools
import logging
from math import asin, cos, radians, sin, sqrt
from pathlib import Path
from typing import Dict, List

import pandas as pd

from powergenome.database import get_data
from powergenome.financials import inflation_price_adjustment
from powergenome.settings import auto_fill_settings
from powergenome.util import map_agg_region_names, reverse_dict_of_lists

logger = logging.getLogger(__name__)


def _validate_transmission_data(
    df: pd.DataFrame, data_table: str, tx_value_col: str
) -> None:
    """Validate transmission constraints data for required columns and duplicates."""
    if tx_value_col not in df.columns:
        raise KeyError(
            f"There is no column {tx_value_col} in the transmission capacity table '{data_table}'"
        )

    if df.duplicated(subset=["region_from", "region_to"]).any():
        dup_lines = df.loc[
            df.duplicated(subset=["region_from", "region_to"]),
            ["region_from", "region_to"],
        ]
        raise KeyError(
            "The transmission table has duplicate lines. This table should only have unique lines.\n",
            dup_lines,
        )


# Suffixes of the directional capacity columns that pair with a ``tx_value_col``. For a
# row with ``region_from`` A and ``region_to`` B, ``<col>_forward`` is the capacity from
# A to B and ``<col>_reverse`` the capacity from B to A.
FORWARD_SUFFIX = "_forward"
REVERSE_SUFFIX = "_reverse"

# Column names used internally once capacity has been split by direction.
_FWD = "tx_forward_mw"
_REV = "tx_reverse_mw"


def _directional_cols(tx_value_col: str) -> tuple:
    """Names of the forward and reverse columns that pair with ``tx_value_col``."""
    return tx_value_col + FORWARD_SUFFIX, tx_value_col + REVERSE_SUFFIX


def _use_directional_capacity(
    df: pd.DataFrame, data_table: str, tx_value_col: str, asymmetric: bool = None
) -> bool:
    """Decide whether to read separate forward and reverse capacity columns.

    ``asymmetric`` is ``None`` (use the directional columns if the table has both),
    ``True`` (require them) or ``False`` (always use ``tx_value_col`` in both directions).
    """
    fwd_col, rev_col = _directional_cols(tx_value_col)
    has_cols = fwd_col in df.columns and rev_col in df.columns
    if asymmetric is False:
        return False
    if asymmetric and not has_cols:
        raise KeyError(
            "The setting 'asymmetric_transmission' is true, but the transmission "
            f"capacity table '{data_table}' doesn't have both '{fwd_col}' and "
            f"'{rev_col}' columns. Add them, or set 'asymmetric_transmission: false' "
            f"to use '{tx_value_col}' in both directions."
        )
    if not has_cols:
        logger.info(
            "The transmission capacity table has no '%s'/'%s' columns, so '%s' is used "
            "as the capacity in both directions of each line.",
            fwd_col,
            rev_col,
            tx_value_col,
        )
    return has_cols


def _validate_directional_data(
    df: pd.DataFrame, data_table: str, tx_value_col: str
) -> None:
    """Check a table with forward/reverse columns lists each region pair only once.

    A pair listed as both A->B and B->A would count each direction twice once the
    rows are combined into one line.
    """
    pairs = set(zip(df["region_from"], df["region_to"]))
    both_ways = sorted({tuple(sorted(p)) for p in pairs if (p[1], p[0]) in pairs})
    if both_ways:
        fwd_col, rev_col = _directional_cols(tx_value_col)
        raise KeyError(
            f"The transmission capacity table '{data_table}' has '{fwd_col}' and "
            f"'{rev_col}' columns, so each region pair should be on one row with "
            "capacity in each direction. These pairs are listed in both directions: "
            f"{both_ways}"
        )


def _filter_and_map_regions(
    df: pd.DataFrame,
    model_regions: List[str],
    region_aggregations: Dict[str, List[str]],
    tx_value_col,
) -> pd.DataFrame:
    """Filter regions and map aggregated region names.

    ``tx_value_col`` is one capacity column name or a list of them; each is summed
    over the base-region rows that map to the same model-region pair.
    """
    value_cols = [tx_value_col] if isinstance(tx_value_col, str) else list(tx_value_col)
    region_agg_map = reverse_dict_of_lists(region_aggregations or {})

    keep_regions = [
        x
        for x in model_regions + list(region_agg_map)
        if x not in region_agg_map.values()
    ]

    # Filter regions
    filtered_df = df.loc[
        (df.region_from.isin(keep_regions)) & (df.region_to.isin(keep_regions)),
        :,
    ].drop(columns="id", errors="ignore")

    # Map region names
    for col in ["region_from", "region_to"]:
        model_col = "model_" + col
        filtered_df = map_agg_region_names(
            df=filtered_df,
            region_agg_map=region_agg_map,
            original_col_name=col,
            new_col_name=model_col,
        )

    # Aggregate transmission capacity
    keep_cols = ["model_region_from", "model_region_to"] + value_cols
    drop_cols = [c for c in filtered_df.columns if c not in keep_cols]
    filtered_df.drop(columns=drop_cols, inplace=True)

    return filtered_df.groupby(["model_region_from", "model_region_to"]).sum()


def _orient_lines(
    df: pd.DataFrame, model_regions: List[str]
) -> pd.DataFrame:
    """Put every line in ``model_regions`` order and combine the two orientations.

    ``df`` is indexed by (model_region_from, model_region_to) with the columns
    ``_FWD`` and ``_REV``. Base-region rows can map to either orientation of the same
    model-region pair (A->B from one row, B->A from another). Rows whose start region
    comes later in ``model_regions`` are flipped, swapping forward and reverse, and
    then summed, so each pair becomes a single line.
    """
    order = {r: i for i, r in enumerate(model_regions)}
    out = df.reset_index()
    out = out.loc[out["model_region_from"] != out["model_region_to"]]
    flip = out["model_region_from"].map(order) > out["model_region_to"].map(order)
    out.loc[flip, ["model_region_from", "model_region_to"]] = out.loc[
        flip, ["model_region_to", "model_region_from"]
    ].to_numpy()
    out.loc[flip, [_FWD, _REV]] = out.loc[flip, [_REV, _FWD]].to_numpy()
    return out.groupby(["model_region_from", "model_region_to"])[[_FWD, _REV]].sum()


def _format_transmission_output(
    df: pd.DataFrame,
    zones: List[str],
    zone_num_map: Dict[str, int],
    tx_value_col: str,
    reverse_col: str = None,
) -> pd.DataFrame:
    """Format the transmission constraints DataFrame for output.

    ``tx_value_col`` becomes ``Line_Max_Flow_MW``, the capacity from ``Start_Zone`` to
    ``End_Zone``. If ``reverse_col`` is given it becomes ``Line_Max_Flow_Reverse_MW``,
    the capacity from ``End_Zone`` to ``Start_Zone``.
    """
    combos = list(itertools.combinations(zones, 2))

    # Add the reverse direction of each combination
    combos += [(to_zone, from_zone) for from_zone, to_zone in combos]

    # Filter to valid combinations and reset index
    output_df = df.loc[[c for c in combos if c in df.index]].reset_index()

    # Add zone mappings and identifiers
    output_df["Start_Zone"] = output_df["model_region_from"].map(zone_num_map)
    output_df["End_Zone"] = output_df["model_region_to"].map(zone_num_map)

    network_lines = pd.Series(range(1, len(output_df) + 1), name="Network_Lines")
    network_zones = pd.Series(
        [f"z{zone_num_map[zone]}" for zone in zones], name="Network_zones"
    )

    output_df = pd.concat([output_df, network_lines, network_zones], axis=1)
    output_df["Line_Max_Flow_MW"] = output_df[tx_value_col]
    flow_cols = ["Line_Max_Flow_MW"]
    if reverse_col:
        output_df["Line_Max_Flow_Reverse_MW"] = output_df[reverse_col]
        flow_cols.append("Line_Max_Flow_Reverse_MW")
    output_df["transmission_path_name"] = (
        output_df["model_region_from"] + "_to_" + output_df["model_region_to"]
    )

    # Apply dtype conversions
    output_df = output_df.astype(
        {
            "Network_zones": "string",
            "Network_Lines": "Int64",
            "Start_Zone": "Int64",
            "End_Zone": "Int64",
            **{c: "Float64" for c in flow_cols},
            "model_region_from": "string",
            "model_region_to": "string",
            "transmission_path_name": "string",
        }
    )

    return output_df[
        [
            "Network_zones",
            "Network_Lines",
            "Start_Zone",
            "End_Zone",
            *flow_cols,
            "model_region_from",
            "model_region_to",
            "transmission_path_name",
        ]
    ].rename(
        columns={"model_region_from": "start_region", "model_region_to": "dest_region"}
    )


@auto_fill_settings()
def agg_transmission_constraints(
    model_regions: List[str] = None,
    region_aggregations: Dict[str, List[str]] = None,
    zone_num_map: Dict[str, int] = None,
    tx_value_col: str = "firm_ttc_mw",
    asymmetric_transmission: bool = None,
) -> pd.DataFrame:
    """Aggregate transmission constraints/capacity between model regions

    Model regions can consist of one or more individual regions. When two or more regions
    are in a model region, the transmission capacity between individual regions is
    combined.

    Values in a user transmission table will override the database transmission table.

    Parameters
    ----------
    model_regions : List[str], optional
        List of model region names. If not provided, it will be taken from `settings["model_regions"]`.
    region_aggregations : Dict[str, List[str]], optional
        Dictionary mapping aggregated region names to lists of individual regions.
        If not provided, it will be taken from `settings["region_aggregations"]`.
    zone_num_map : Dict[str, int], optional
        Dictionary mapping region names to zone numbers (e.g., {"region1": 1, "region2": 2}).
        If not provided, it will be taken from `settings["zone_num_map"]`.
    tx_value_col : str, optional
        Name of the data column that contains transmission capacity values.
        Default is "firm_ttc_mw". If not specified, a warning will be logged and "firm_ttc_mw"
        will be used as the default value.
    asymmetric_transmission : bool, optional
        Whether to read separate capacities for each direction of a line from the
        columns ``<tx_value_col>_forward`` (``region_from`` to ``region_to``) and
        ``<tx_value_col>_reverse`` (``region_to`` to ``region_from``). ``None`` (the
        default) uses them when the table has both; ``True`` requires them; ``False``
        uses ``tx_value_col`` in both directions. If not provided, it is taken from
        `settings["asymmetric_transmission"]`.

    Returns
    -------
    pd.DataFrame
        Network lines connecting regions, one per model-region pair. ``Start_Zone`` is
        the region that comes first in ``model_regions``, and ``Line_Max_Flow_MW`` is
        the capacity from ``Start_Zone`` to ``End_Zone``. With directional capacity,
        ``Line_Max_Flow_Reverse_MW`` is the capacity from ``End_Zone`` to
        ``Start_Zone``. Base-region rows that map to either orientation of a pair are
        summed into that line.

    Raises
    ------
    KeyError
        The specified data column is not in the database transmission table
    KeyError
        The database transmission table has duplicate lines in the same direction
    """
    if not tx_value_col:
        logger.warning(
            "No transmission value column (e.g. firm vs non-firm) was specified in the "
            "settings. The column 'firm_ttc_mw' will be used as a default. This is a change "
            "from previous versions of PG, where 'nonfirm_ttc_mw' was used. Firm transmission "
            "capacity is lower or equal to non-firm capacity."
        )
        tx_value_col = "firm_ttc_mw"

    # Load and validate transmission data
    logger.debug("Loading transmission constraints from the database")
    transmission_constraints_table = get_data("transmission_constraints")
    _validate_transmission_data(
        transmission_constraints_table, "transmission_constraints", tx_value_col
    )

    directional = _use_directional_capacity(
        transmission_constraints_table,
        "transmission_constraints",
        tx_value_col,
        asymmetric_transmission,
    )

    if directional:
        _validate_directional_data(
            transmission_constraints_table, "transmission_constraints", tx_value_col
        )
        fwd_col, rev_col = _directional_cols(tx_value_col)
        logger.debug(
            "Using directional transmission capacity from '%s' and '%s'",
            fwd_col,
            rev_col,
        )
        line_table = transmission_constraints_table.rename(
            columns={fwd_col: _FWD, rev_col: _REV}
        )
    else:
        # One capacity for both directions of each row.
        line_table = transmission_constraints_table.drop(
            columns=[c for c in (_FWD, _REV) if c in transmission_constraints_table]
        ).assign(
            **{
                _FWD: transmission_constraints_table[tx_value_col],
                _REV: transmission_constraints_table[tx_value_col],
            }
        )

    # Map base regions to model regions, then combine rows that map to either
    # orientation of a model-region pair into a single line.
    logger.debug("Map and aggregate region names for transmission constraints")
    aggregated_data = _filter_and_map_regions(
        line_table, model_regions, region_aggregations, [_FWD, _REV]
    ).pipe(_orient_lines, model_regions=model_regions)

    return _format_transmission_output(
        aggregated_data,
        model_regions,
        zone_num_map,
        _FWD,
        reverse_col=_REV if directional else None,
    )


@auto_fill_settings()
def load_tx_costs(
    target_usd_year: int = None,
    zone_num_map: Dict[str, int] = None,
) -> pd.DataFrame:
    """Load transmission cost data and adjust for inflation.

    Load a data table with cost and line loss of each interregional transmission
    line. Map the region names to zones (z1 to zM) and adjust the total cost columns
    to the target dollar year if specified.

    Parameters
    ----------
    target_usd_year : int, optional
        Desired final dollar year for cost columns, by default None. If None, no
        inflation adjustment is made.
    zone_num_map : Dict[str, int], optional
        Dictionary mapping region names to zone numbers (e.g., {"region1": 1, "region2": 2}).

    Returns
    -------
    pd.DataFrame
        Cost and line loss data for transmission lines between model regions.
        Contains columns "start_region", "dest_region", "zone_1", "zone_2",
        "total_interconnect_annuity_mw", "total_interconnect_cost_mw", "dollar_year",
        and "adjusted_dollar_year" (if target_usd_year is specified).

    Raises
    ------
    KeyError
        If required columns are missing from the loaded data.
    """
    df = get_data("transmission_cost")

    # Validate required columns
    required_cols = [
        "start_region",
        "dest_region",
        "total_interconnect_annuity_mw",
        "total_interconnect_cost_mw",
        "dollar_year",
    ]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise KeyError(
            f"Missing required columns in transmission cost data: {missing_cols}"
        )

    df["zone_1"] = df["start_region"].map(zone_num_map)
    df["zone_2"] = df["dest_region"].map(zone_num_map)
    df = df.dropna(subset=["zone_1", "zone_2"])

    if target_usd_year:
        # Apply inflation adjustment
        adjusted_annuities = []
        adjusted_costs = []
        for row in df.itertuples():
            adj_annuity = inflation_price_adjustment(
                row.total_interconnect_annuity_mw,
                row.dollar_year,
                target_usd_year,
            )  # .round(0)
            adjusted_annuities.append(adj_annuity)

            adj_cost = inflation_price_adjustment(
                row.total_interconnect_cost_mw,
                row.dollar_year,
                target_usd_year,
            )  # .round(0)
            adjusted_costs.append(adj_cost)

        df["total_interconnect_annuity_mw"] = adjusted_annuities
        df["total_interconnect_cost_mw"] = adjusted_costs
        df["adjusted_dollar_year"] = target_usd_year

    return df


def insert_tx_costs(tx_df: pd.DataFrame, tx_costs: pd.DataFrame) -> pd.DataFrame:
    """Insert transmission costs and line loss data into transmission dataframe.

    Merge transmission cost data with the existing transmission constraints dataframe.
    The cost data can include lines not present in the original transmission dataframe,
    effectively creating new potential transmission lines with zero existing capacity.

    Parameters
    ----------
    tx_df : pd.DataFrame
        Dataframe of interregional transmission lines. Must have columns
        "start_region", "dest_region", and other transmission constraint columns.
    tx_costs : pd.DataFrame
        Dataframe of transmission costs and line loss. Should have columns
        "start_region", "dest_region", "zone_1", "zone_2", "total_interconnect_annuity_mw",
        "total_interconnect_cost_mw", and optionally "total_line_loss_frac".
        Cost values should already be adjusted to the desired dollar year.

    Returns
    -------
    pd.DataFrame
        Transmission dataframe with added cost and line loss columns:
        "Line_Reinforcement_Cost_per_MWyr", "Line_Reinforcement_Cost_per_MW",
        and "Line_Loss_Percentage".

    Notes
    -----
    This function creates bidirectional cost data by duplicating each cost entry
    with swapped start/destination regions to ensure costs are available for
    transmission in both directions.
    """
    if tx_df.empty:
        return tx_df

    # Clean and prepare cost data
    tx_costs_clean = tx_costs.dropna(subset=["zone_1", "zone_2"], how="any").copy()

    # Rename cost columns to match expected output format
    cost_column_mapping = {
        "total_interconnect_annuity_mw": "Line_Reinforcement_Cost_per_MWyr",
        "total_interconnect_cost_mw": "Line_Reinforcement_Cost_per_MW",
        "total_line_loss_frac": "Line_Loss_Percentage",
    }
    tx_costs_clean = tx_costs_clean.rename(columns=cost_column_mapping)

    # Create bidirectional cost data by including both directions
    tx_costs_bidirectional = pd.concat(
        [
            tx_costs_clean,
            tx_costs_clean.rename(
                columns={
                    "start_region": "dest_region",
                    "dest_region": "start_region",
                    "zone_1": "zone_2",
                    "zone_2": "zone_1",
                }
            ),
        ],
        ignore_index=True,
    ).drop_duplicates(subset=["start_region", "dest_region"])

    # Select only the columns needed for merging
    merge_columns = ["start_region", "dest_region"]
    cost_columns = [
        col
        for col in cost_column_mapping.values()
        if col in tx_costs_bidirectional.columns
    ]

    # Merge with transmission dataframe
    result_df = pd.merge(
        tx_df,
        tx_costs_bidirectional[merge_columns + cost_columns],
        on=merge_columns,
        how="left",
        validate="one_to_one",
    )

    return result_df
