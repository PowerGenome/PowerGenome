# Demand Settings

These parameters control electricity demand data sources for the model.

## Demand Data

### `demand_table`

**Type**: String or dictionary
**Required**: Yes
**Example**: See below

Table containing hourly electricity demand projections for all model regions and planning periods.

**Simple**:

```yaml
demand_table: load_curves.csv
```

**Advanced** (with scenario selection):

```yaml
demand_table:
  table_name: demand_timeseries.parquet
  scenario: high_electrification
```

**Required columns**:

- `region`: Base region name, or a model region that is not aggregated
- `time_index`: Hour index
- `load_mw`: Demand in MW
- `year`: Planning year

**Optional columns**:

- `scenario`: Demand scenario identifier (reference, high_ev, high_electrification, etc.)
- `weather_year`: Weather data vintage year

**Format**: Tidy/long format with one row per region-time-year observation.

**Example demand CSV**:

```csv
time_index,weather_year,region,load_mw,year,scenario
1,2012,CA_N,15234.5,2030,reference
2,2012,CA_N,14123.2,2030,reference
3,2012,CA_N,13890.4,2030,reference
1,2012,CA_S,12450.8,2030,reference
...
1,2012,CA_N,16890.2,2040,reference
2,2012,CA_N,15678.9,2040,reference
...
```

!!! important "Multi-Period Coverage"
    The `demand_table` should contain hourly demand projections for **all future modeling periods**. For example, if your model runs from 2030 to 2050 in 5-year increments, the table should include demand data for 2030, 2035, 2040, 2045, and 2050.

### Demand Scenarios

Use the `scenario` column to manage different demand futures:

```yaml
demand_table:
  table_name: demand_projections.parquet
  scenario: high_electrification  # Options: reference, high_ev, high_electrification
```

Common scenarios:

- **reference**: Base case load growth
- **high_ev**: Increased electric vehicle adoption
- **high_electrification**: Widespread building/industrial electrification
- **low_growth**: Slower demand growth with efficiency improvements

## Supplemental Demand

### `supplemental_demand_table`

**Type**: String or dictionary
**Required**: No
**Example**: See below

Optional table of additional hourly demand (e.g. data-center forecasts, new industrial loads) to add on top of the baseline demand profiles.

**How it is applied**: Supplemental demand is joined into the **base load data stage** inside `make_load_curves` — in long format, one row per (region × hour), *before* per-weather-year hours are renumbered to 1..N and *before* base regions are aggregated into model regions. Rows sharing the same `(region, weather_year, time_index)` are summed with the base load, so **no block-tiling is used** and **weather years of unequal length** (e.g. an 8 784-hour leap year next to a normal 8 760-hour year) are handled correctly. A `weather_year: all` row expands to one copy for each weather year actually present in the load data, rather than tiling a fixed block size.

**Simple** (file in `data_location` folder, or co-located with a database):

```yaml
supplemental_demand_table: supplemental_demand.csv
```

**Advanced** (with scenario selection):

```yaml
supplemental_demand_table:
  table_name: supplemental_demand.csv
  scenario: high_data_center
```

**Required columns**:

- `region`: Base region **or** model region name. Base region names are mapped to the
  aggregated model region that contains them (per `region_aggregations`); model region
  names are used as-is. Names matching neither a known base region nor a model region
  are logged as a warning and ignored.
- `time_index`: Integer hour index (1-based) **or** the strings `all` / `all_hours`
- `load_mw`: MW of demand to add

**Optional columns**:

- `year`: When present, rows are filtered to the current `model_year`
- `scenario`: Scenario identifier; when present, exactly one scenario must remain after
  loading. If multiple scenarios are found and none has been selected, PowerGenome raises
  a descriptive error listing the available scenario names and showing how to select one
  (see below).
- `weather_year`: When present, controls which weather-year the row applies to:
  `all` applies the row to every weather year present in the load data, a specific
  value (e.g. `2012`) applies it only to that weather year, and a **blank** value
  causes the row to be skipped. There is **no fixed block size**: an `all` row expands
  to one copy for each weather year actually present, and weather years of different
  lengths are supported. When the load data spans multiple weather years (its weather
  years are known via the `weather_year` setting), every weather year must be covered
  by either a specific-value row or an `all` row; a missing weather year raises an
  error naming the uncovered years. A specific `weather_year` that does not match any
  weather year in the load data raises a descriptive error telling you to set the
  `weather_year` setting. No coverage check is performed when this column is absent.

**`time_index` values**:

- **`all` / `all_hours`** – adds the demand increment to every hour of the weather
  year(s) selected by `weather_year` (flat load addition). For each selected weather
  year, one copy is added per hour actually present in that weather year.
- **Integer** – adds the demand increment only to the hour with that index; with
  `weather_year` set to `all`, it is applied to that hour in every weather year.

**Scenario handling**:

If the supplemental demand file contains multiple scenarios and no scenario is specified, PowerGenome raises:

```
ValueError: The supplemental_demand table contains multiple scenarios
('baseline', 'high_data_center') but no scenario has been selected.
Specify which scenario to use in your settings file, for example:

    supplemental_demand_table:
      table_name: supplemental_demand.csv
      scenario: baseline
```

**File co-located with a database**:

When `data_location` points to a database file (`.db`, `.duckdb`), a filename with a
`.csv` or `.parquet` extension is resolved relative to the database's parent directory:

```yaml
data_location: /data/pg_data.db
supplemental_demand_table: supplemental_demand.csv  # → /data/supplemental_demand.csv
```

**Example supplemental demand CSV**:

```csv
region,time_index,load_mw,year,scenario
WEST,all_hours,500,2030,base_data_center
WEST,all_hours,800,2035,base_data_center
EAST,all_hours,200,2030,base_data_center
EAST,1,300,2030,base_data_center
WEST,all_hours,1000,2030,high_data_center
WEST,all_hours,1500,2035,high_data_center
EAST,all_hours,400,2030,high_data_center
```

For a step-by-step guide see [Add Supplemental Hourly Demand](../../how-to/add-supplemental-demand.md).

## Flexible Demand

### `flexible_demand_table`

**Type**: String or dictionary
**Required**: When `flexible_demand_resources` is set
**Example**: See below

Long-format table of hourly load for each flexible demand resource. Its rows go through the same year, region, weather-year, region aggregation and UTC handling as `demand_table`.

```yaml
flexible_demand_table:
  table_name: flexible_demand.parquet
  scenario: high_ev
```

**Required columns**: `resource`, `region`, `time_index`, `load_mw`

**Optional columns**: `year`, `weather_year`, `scenario`

### `flexible_demand_resources`

**Type**: Dictionary keyed by planning year, then resource name
**Required**: No

Creates a GenX flexible demand resource in each model region for every resource listed for the current planning year.

```yaml
flexible_demand_resources:
  2035:
    ev_charging:
      fraction_shiftable: 0.8
      included_in_demand: true
      parameter_values:
        Max_Flexible_Demand_Delay: 5
        Max_Flexible_Demand_Advance: 0
        Flexible_Demand_Energy_Eff: 1.0
```

- `fraction_shiftable` (required): `Existing_Cap_MW` is the peak hourly load over all modeled weather years times this value.
- `included_in_demand` (default `true`): whether `demand_table` already includes this load. When `false`, the load is added to demand.
- `parameter_values`: columns copied into the generators file.

**Deprecated inputs**:

- `demand_response_fn` / `demand_response`: a 4-row-header CSV. It is read only when `flexible_demand_table` isn't set, and supports one weather year.
- `regional_load_includes_demand_response`: fallback for `included_in_demand`.
- `electrification_stock_fn` / `electrification_scenario`.

For a step-by-step guide see [Add Flexible Demand Resources](../../how-to/add-flexible-demand.md).

## Related Settings

- [Data Tables](data-tables.md): Format specification for all data tables
- [Regions](regions.md): Model region definitions
- [Model Definition](model-definition.md): Planning years configuration
