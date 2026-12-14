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
- `year`: Planning year. A `model_year` missing from the table is interpolated
  from the years before and after it (see **Multi-Period Coverage** below).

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
    The `demand_table` must cover the range of modeling periods: it needs a year at or before the first planning year and a year at or after the last one. Planning years that are not in the table are interpolated. For example, a table with demand for 2030, 2040, and 2050 covers a model that runs from 2030 to 2050 in 5-year increments.

    When the table has no rows for a `model_year` that falls between two of its years, PowerGenome interpolates demand linearly, hour by hour, between the nearest earlier and later years. For 2035 from 2030 and 2040, each hour's demand is the average of that hour in 2030 and 2040; for 2032 it is 80% of the 2030 value plus 20% of the 2040 value. Both years must contain non-null demand for the same regions and hours for each weather year used. If the two years cover different weather years, set `weather_year` to one or more years present in both demand years and in the other hourly inputs. Otherwise, PowerGenome raises an error rather than dropping hours from demand alone. A `model_year` before the first or after the last year in the table also raises an error.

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

- `year`: When present, rows are filtered to the current `model_year`. A
  `model_year` between two years in the table uses the rows of both years, with
  `load_mw` scaled by linear interpolation weights (for 2035 from 2030 and 2040,
  half of each). Because supplemental rows are added together, the two years can
  list different regions or hours: a row missing from one year counts as zero in
  that year. A `model_year` before the table's first year adds no supplemental
  demand, and one after its last year adds none and logs a warning.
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

## Related Settings

- [Data Tables](data-tables.md): Format specification for all data tables
- [Regions](regions.md): Model region definitions
- [Model Definition](model-definition.md): Planning years configuration
