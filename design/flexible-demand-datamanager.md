# Design: Flexible demand through DataManager

Status: implemented (uncommitted) · 2026-12-03 — see "Decisions" at the end

## Problem

Base demand (`demand_table`) and `supplemental_demand_table` now come from
DataManager in long format, and they support `year`, `scenario`,
`weather_year`, region aggregation and the UTC shift. Flexible demand still has
only two older ways in:

1. **`demand_response_fn`**: a wide CSV with a 4-row header
   (resource / year / scenario / region), read with `pd.read_csv` by
   `make_demand_response_profiles` (`external_data.py:18`). It is read twice,
   from two paths that are built differently:
   - `load_profiles.py:308` uses `Path(input_folder)`;
   - `generators.py:2170` uses `Path.cwd() / input_folder`.
2. **`electrification_stock_fn` + `electrification_scenario`**: the EFS
   stock-based profiles (`electrification_profiles`,
   `load_demand_response_efs_profile`).

What goes wrong:

- **No weather years.** The flexible profile is one 8760-hour year. In a
  multi-weather-year run, `make_generator_variability` stacks it with
  N×8760-hour profiles from other resources, so the run fails or the
  profiles are misaligned.
- **No check against the demand table.**
  - When `regional_load_includes_demand_response: true`, nothing checks that
    the flexible load is actually inside the demand table.
  - When it is false or missing (the default), the full profile is added on
    top, and regions that don't match are skipped without a warning.
- **Different transforms.** Region aggregation, Feb 29 removal and the UTC
  shift are applied separately from the base-load path. The DR CSV must already
  be in model regions.
- **Undocumented setting.** `regional_load_includes_demand_response` isn't in
  the docs.

## Goals

- Read flexible demand from a standard DataManager table in the same long
  format as `demand`/`supplemental_demand`, so it can be a CSV, a Parquet file
  or a table in a database.
- Use the same long-to-wide transform as base load: year/region/weather-year
  filters, region aggregation, hour renumbering, Feb 29 removal and UTC shift.
  Flexible and base profiles then line up hour for hour.
- Read the data once per model year and share it between the load and
  generator code.
- Make "already in the demand table or added on top" explicit for each
  resource, and document it.
- Keep `flexible_demand_resources` (`fraction_shiftable`, `parameter_values`)
  as the place where resource parameters are set.

## Proposed design

### 1. New standard table `flexible_demand`

Add to `DataManager.STANDARD_TABLE_MAPPING`:

```python
"flexible_demand_table": "flexible_demand",
```

Schema (long format, matching `demand`):

| Column | Required | Notes |
| --- | --- | --- |
| `resource` | yes | Must match a key under `flexible_demand_resources[model_year]` |
| `region` | yes | Base region (aggregated to model regions like `demand`) |
| `time_index` | yes | Hour within the weather year, 1-based |
| `load_mw` | yes | Hourly flexible load in MW |
| `year` | yes | Planning year |
| `weather_year` | if `demand` has it | Same values as the `demand` table |
| `scenario` | no | Choose one with the table's `scenario:` key; same rule as `supplemental_demand` |

Settings:

```yaml
flexible_demand_table:
  table_name: flexible_demand.parquet
  scenario: high_electrification

flexible_demand_resources:
  2035:
    ev_charging:
      fraction_shiftable: 0.8
      included_in_demand: true      # new, see section 3
      parameter_values:
        Max_Flexible_Demand_Delay: 5
        Max_Flexible_Demand_Advance: 0
        Flexible_Demand_Energy_Eff: 1.0
    water_heating:
      fraction_shiftable: 0.5
      included_in_demand: false
      parameter_values: {...}
```

### 2. Shared long-to-wide transform

Move the second half of `make_load_curves` (`load_profiles.py:~200-300`) into a
helper, and have `make_load_curves` call it:

```python
def _long_load_to_wide(
    df_long, settings, keep_regions, region_agg_map, weather_years
) -> pd.DataFrame:
    """Renumber hours, aggregate to model regions, drop Feb 29, apply UTC shift."""
```

A new loader uses the same helper:

```python
def load_flexible_demand_profiles(settings) -> dict[str, pd.DataFrame]:
    """Return {resource: wide DataFrame (time_index x model_region)} for model_year."""
```

- Filters: `year = model_year`, `region in keep_regions`, and
  `weather_year in weather_years` when the column exists. Resolve weather years
  the same way `make_load_curves` does, preferably by reading them from the
  `demand` table so both use the same set.
- Errors:
  - a resource in `flexible_demand_resources[model_year]` has no rows in the
    table;
  - more than one scenario remains after filtering.
- Warnings:
  - the table has resources that aren't configured (they are ignored);
  - configured model regions with no rows for a resource.
- After transforming, `assert profile.index.equals(base_load.index)`.
- Memoize by `(model_year, case_id)`, or compute once in the run pipeline and
  pass it in (see section 4).

### 3. Included vs added, per resource

Replace the global `regional_load_includes_demand_response` with a
per-resource `included_in_demand` (default `true`).

**Why default to `true`:** the new demand table setup is meant to hold total
demand. Defaulting to "added" is how double counting happens without anyone
noticing.

**Migration:** keep the old global key as a fallback default, and log a
deprecation warning when it is used.

In `make_gross_demand` (`load_profiles.py:~1111`):

```python
flex = load_flexible_demand_profiles(settings)
for resource, prof in flex.items():
    if not resource_params(resource).get("included_in_demand", True):
        load[prof.columns] += prof
    else:
        _check_flex_within_demand(load, prof, resource)
```

`_check_flex_within_demand` warns, with region and number of hours, when
flexible load is larger than total demand in any hour. That is a cheap check
that the "included" assumption holds.

GenX expects the `Demand` input to include flexible load in both cases. The
flag only says whether PowerGenome has to add it.

### 4. Generator rows

`create_demand_response_gen_rows` (`generators.py:2128`) uses the same
profiles instead of reading the CSV or EFS:

- **Shared profiles.** `GeneratorClusters` already receives `gross_demand`. Add
  `flexible_demand_profiles` next to it, filled from the same call, so the load
  side and the generator side always use the same data.
- **Profile length.** `profile = prof[region] / prof[region].max()` runs over
  the full N×8760 axis, so `make_generator_variability` gets profiles of the
  same length.
- **Capacity.** `Existing_Cap_MW = peak × fraction_shiftable`, where the peak
  is taken over all modeled weather years. This is an open question, see
  below.
- **Cleanup.** Remove the one-region `squeeze` workaround: `dr_capacity` is a
  Series indexed by region from the start.

The trigger at `generators.py:2564` becomes "`flexible_demand_resources` has
entries for this model year and the `flexible_demand` table exists".

### 5. Validation (`validate.py`)

- A `flexible_demand_resources[year]` entry is set without a `flexible_demand`
  table (or a legacy source): error.
- The table exists but `flexible_demand_resources` has no entry for the model
  year: info message saying the table is unused.
- Unknown keys in a resource entry, for example a typo in `fraction_shiftable`:
  error.

### 6. Old inputs

| Input | Plan |
| --- | --- |
| `demand_response_fn` | Keep for one release with a `DeprecationWarning`. Add `powergenome.util.convert_dr_csv_to_long()`, or a CLI subcommand, to turn the 4-row-header CSV into the new long format. Remove the double read now by routing it through the same loader. |
| `regional_load_includes_demand_response` | Fallback default for `included_in_demand`; deprecated. |
| `electrification_stock_fn` / `electrification_scenario` / `EFS_DATA` | Deprecate. Users should write the stock-based profiles into a `flexible_demand` table. Also remove the commented-out EFS sector code in `make_load_curves`. |

### 7. Docs

- New how-to `docs/how-to/add-flexible-demand.md`, modeled on
  `add-supplemental-demand.md`. It should cover the schema, scenario and
  weather-year handling, `included_in_demand`, and the GenX parameters.
- Add `flexible_demand_table` and `flexible_demand_resources` to
  `docs/reference/settings/demand.md`.
- Update the `demand_response_fn` row in
  `docs/tutorials/where-data-files-go.md`.

## Tests

- **Long-to-wide parity:** a base-load fixture run through the extracted
  `_long_load_to_wide` gives the same result as the current `make_load_curves`.
- **Multi-weather-year:** two weather years produce a flexible profile and a
  variability column of length 17520, with indexes equal to the load index.
- **Region aggregation:** base-region flexible rows sum into the aggregated
  model region.
- **`included_in_demand`:**
  - `false` adds the profile to load;
  - `true` leaves load unchanged;
  - `true` with flexible load larger than demand logs a warning.
- **Errors:** a configured resource missing from the table; more than one
  scenario left after filtering.
- **Legacy CSV:** goes through the loader, gives the same result as today, and
  emits a deprecation warning.
- **Capacity:** `Existing_Cap_MW == peak × fraction_shiftable` for each region.

## Decisions (2026-12-03)

1. `Existing_Cap_MW` uses the peak over all modeled weather years.
2. `included_in_demand` defaults to `true`.
3. Tagging flexible subsectors in the `demand` table is out of scope for now.
4. One scalar `fraction_shiftable` per resource and year.

## What was built, and differences from the proposal

- **`year` column:** optional in the `flexible_demand` table, the same as in
  `supplemental_demand`. The proposal listed it as required.
- **No CSV converter yet:** `convert_dr_csv_to_long` is not implemented. The
  legacy CSV is still read through the new loader, with a deprecation warning,
  and raises an error when more than one weather year is modeled.
- **EFS path:** it logs a deprecation warning but otherwise runs as before. The
  commented-out EFS sector code in `make_load_curves` has not been removed.
- **`demand_response_resource_capacity`:** removed from `external_data.py`.
  Capacity is now calculated in `create_demand_response_gen_rows`.
- **Validation:** `flexible_demand_resources` keys are checked in phase 1, and
  the table's resources and columns in phase 2.
