# Add Flexible Demand Resources

This guide explains how to model flexible (shiftable) demand, such as EV charging or water heating, as GenX flexible demand resources.

For the full parameter reference see [Demand Settings](../reference/settings/demand.md#flexible-demand).

---

## How it works

You provide two things:

- **Hourly load for each flexible resource** in the `flexible_demand` table.
- **Parameters for each resource** under `flexible_demand_resources` in your settings. These set how much of the load can shift and the GenX flexible demand inputs.

For each resource and model region, PowerGenome creates a flexible demand resource where:

- `Existing_Cap_MW` is the peak hourly load over **all modeled weather years** × `fraction_shiftable`.
- The hourly profile is the load divided by that same peak.

GenX expects the `Demand` input to include the flexible load. The `included_in_demand` setting tells PowerGenome whether your demand table already includes it:

- **`included_in_demand: true` (the default):** the load is already in the demand table. Demand is left as is. PowerGenome logs a warning for any hours where flexible load is larger than total demand, because that means the two tables don't match.
- **`included_in_demand: false`:** the load is added on top of the demand table.

Flexible demand goes through the same steps as the `demand` table, so the two line up hour for hour:

- year, region and weather-year filtering;
- region aggregation;
- leap-day removal;
- the `utc_offset` shift.

---

## Step 1: Create the flexible demand file

Create a CSV or Parquet file in long format, one row per resource, region and hour:

| Column | Required | Description |
| --- | --- | --- |
| `resource` | Yes | Resource name. Must match a key under `flexible_demand_resources.<year>` |
| `region` | Yes | Base region **or** unaggregated model region, the same as in the `demand` table |
| `time_index` | Yes | Hour within the weather year (1-based) |
| `load_mw` | Yes | Flexible load in MW |
| `year` | No | Planning year. When present, rows are filtered to the current `model_year` |
| `weather_year` | No | Weather year. Use the same values as the `demand` table |
| `scenario` | No | Scenario name. At most one may remain after filtering |

```csv
resource,region,time_index,load_mw,year,weather_year,scenario
ev_charging,CA_N,1,812.4,2035,2012,high_ev
ev_charging,CA_N,2,655.1,2035,2012,high_ev
...
water_heating,CA_N,1,120.3,2035,2012,high_ev
...
```

**Weather years:**

- **The file has a `weather_year` column:** rows are filtered to the modeled weather years and lined up with the matching demand rows.
- **The file has no `weather_year` column:** the same profile is used for every modeled weather year.
- **Hours don't match:** if the flexible demand hours don't match the demand hours (for example, a profile with 8760 hours used with a leap weather year), PowerGenome raises an error.

---

## Step 2: Point settings at the file

```yaml
# settings/data.yml
flexible_demand_table: flexible_demand.csv
```

To select a scenario, use the dictionary form, the same as other tables:

```yaml
flexible_demand_table:
  table_name: flexible_demand.parquet
  scenario: high_ev
```

See [Configure Data Tables](configure-data-tables.md) for files next to a database, tables inside a database, and combining several files.

---

## Step 3: Configure the resources

```yaml
flexible_demand_resources:
  2035:
    ev_charging:
      fraction_shiftable: 0.8
      # included_in_demand: true   # default
      parameter_values:
        Max_Flexible_Demand_Delay: 5
        Max_Flexible_Demand_Advance: 0
        Flexible_Demand_Energy_Eff: 1.0
    water_heating:
      fraction_shiftable: 0.5
      included_in_demand: false     # not in the demand table; add it
      parameter_values:
        Max_Flexible_Demand_Delay: 2
        Max_Flexible_Demand_Advance: 2
        Flexible_Demand_Energy_Eff: 1.0
```

| Key | Required | Description |
| --- | --- | --- |
| `fraction_shiftable` | Yes | Fraction (0–1) of the peak load that can shift; sets `Existing_Cap_MW` |
| `included_in_demand` | No | `true` (default) if the load is already in the demand table; `false` to add it |
| `parameter_values` | No | Columns written to the generators file, such as the GenX `Max_Flexible_Demand_*` inputs |

Only resources listed for the current planning year are created. Resources in the table that aren't listed are ignored.

Run `powergenome-validate` (see [Validate Settings](validate-settings.md)) to catch:

- missing or misspelled keys;
- `fraction_shiftable` values outside 0–1;
- configured resources that have no rows in the table.

---

## Migrating from older inputs

| Old input | What to do |
| --- | --- |
| `demand_response_fn` (CSV with a 4-row header) | Still read when no `flexible_demand_table` is set, with a deprecation warning. It supports a single weather year only. Convert it to the long format above. |
| `regional_load_includes_demand_response` | Deprecated. It is used only when a resource has no `included_in_demand`. Set `included_in_demand` for each resource instead. |
| `electrification_stock_fn` / `electrification_scenario` | Deprecated. Write the stock-based profiles into a `flexible_demand` table. |

!!! warning "Default changed"
    The old behavior added `demand_response_fn` load on top of demand unless
    `regional_load_includes_demand_response: true` was set. The new default is
    `included_in_demand: true`. If you relied on the old default, set
    `included_in_demand: false` for each resource.
