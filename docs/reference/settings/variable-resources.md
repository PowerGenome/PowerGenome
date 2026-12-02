# Variable Resources Settings

The variable resource registry links technology names to the data that gives a
resource its hourly profile. It decides which existing generators get a
variable profile and which new-build technologies get renewable clusters.

PowerGenome ships a default registry in
[`powergenome/data/variable_resources.yml`](https://github.com/PowerGenome/PowerGenome/blob/main/powergenome/data/variable_resources.yml).
It covers solar, onshore and offshore wind, geothermal and hydro. Use the
`variable_resources` setting to add a resource, such as existing geothermal,
without a code change.

## `variable_resources`

**Type**: Dictionary of resource definitions
**Required**: No
**Default**: The packaged registry

Each key names a resource. A resource has an `existing` side, a `new_build`
side, or both. Each side is one entry or a list of entries.

```yaml
variable_resources:
  geothermal:
    existing:
      technology: [Geothermal]
      resource_group: {technology: geothermal}
    new_build:
      - technology: Geothermal
        detail: [HydroFlash]
        resource_group: {technology: geothermal, type: geohydroflash}
      - technology: Geothermal
        detail: [HydroBinary]
        resource_group: {technology: geothermal, type: geohydrobinary}
```

### Merging with the defaults

- A resource key that is also in the defaults replaces that default whole. To
  change one side, repeat the side you are keeping.
- A new key adds a resource.
- A key set to `null` removes the default resource.

```yaml
variable_resources:
  hydro_reeds: null   # Do not give ReEDS hydro classes a profile
```

### Registry files

`variable_resources` can also name a registry YAML file, or list files and
mappings that are merged in order. A data release can then ship its own
registry file naming its profile files:

```yaml
variable_resources:
  - ~/PowerGenome-data/variable_resources.yml
  - geothermal: null    # Later items override earlier ones
```

A registry file holds resource definitions, either at the top level or under
a `variable_resources` key. Relative file paths resolve from the working
directory, like `RESOURCE_GROUPS`.

### `existing` entries

| Key | Description |
| --- | --- |
| `technology` | One name or a list of names from the generators table's `technology` column. |
| `profiles` | A tidy profile file with one profile per region. See [Existing profile files](#existing-profile-files). |
| `resource_group` | **Deprecated.** Keys that select one JSON resource group in `RESOURCE_GROUPS`. PowerGenome adds `existing: true`. |

Each entry has either `profiles` or `resource_group`. An existing generator
cluster whose technology no entry claims keeps the dispatchable default (no
profile).

!!! warning "JSON resource groups for existing resources are deprecated"
    Existing entries that use `resource_group` still work for one release and
    log a deprecation warning. Replace them with a `profiles` file.

### Existing profile files

A profile file is a tidy Parquet or CSV table:

| Column | Required | Description |
| --- | --- | --- |
| `region` | Yes | Base region name. |
| `time_index` | Yes | Hour within the weather year, contiguous. |
| `value` | Yes | Capacity factor (0–1). |
| `weather_year` | No | Weather year. Selected with the `weather_year` setting; with no setting, all years are joined in order. |
| `zone_set` | No | Region definition the row belongs to, such as `z134`. Selected with [`zone_set`](regions.md#zone_set). |

A relative `profiles` name is looked up in the folder of the registry file
that defined the resource, then in each `RESOURCE_GROUP_PROFILES` folder.
An absolute path is used as it is.

For each existing generator cluster, PowerGenome averages the profiles of the
model region's base regions, weighted by the capacity of the cluster's
operating units in each base region (all its units if none operate). Capacity
comes from the generators table; the profile file needs no capacity.

If a base region where the cluster has capacity has no complete profile, that
share of the cluster's capacity uses availability 1.0 and counts against
[`existing_resource_profile_fallback_max_demand_fraction`](existing-generators.md#existing_resource_profile_fallback_max_demand_fraction).
When no base region has a profile, the whole cluster uses availability 1.0
under the same limit.

### `new_build` entries

| Key | Description |
| --- | --- |
| `technology` | One name or a list of names, matched against the technology part of a new-build name. |
| `detail` | Optional. One name or a list, matched against the detail part. With no `detail`, the entry matches every detail. |
| `supply_curve` | A supply curve table with one row per candidate site. See [Supply curves](#supply-curves). |
| `profiles` | A tidy profile file for the supply curve's sites. |
| `cluster_keys` | Optional, with `supply_curve`. Keys a `renewables_clusters` entry repeats to use this entry. Must include `technology`. Default: `{technology: <resource key>}`. |
| `resource_group` | **Deprecated.** Keys that select a JSON resource group in `RESOURCE_GROUPS`, also used as the cluster keys. PowerGenome adds `existing: false`. |

Each entry has either `supply_curve` and `profiles`, or `resource_group`.
File names resolve as described for [existing profile files](#existing-profile-files).

New-build names have the form `<technology>_<detail>_<cost_case>`, as built
from [`new_resources`](new-build.md#new_resources). The detail still picks the
cost row; it does not choose sites or profiles beyond selecting the entry.

A [`renewables_clusters`](new-build.md#renewables_clusters) entry applies to a
new-build technology when it repeats every cluster key of the matched entry.
For example, `OffShoreWind_OTRG3_Moderate` matches the default entry with
`resource_group: {technology: offshorewind, turbine_type: fixed}`, so its
clusters need `technology: offshorewind` and `turbine_type: fixed`.

```yaml
variable_resources:
  offshorewind:
    new_build:
      - technology: OffShoreWind
        detail: [OTRG1, OTRG2, OTRG3, OTRG4, OTRG5, OTRG6, OTRG7]
        supply_curve: offshorewind_fixed_supply_curve.parquet
        profiles: offshorewind_fixed_profiles.parquet
        cluster_keys: {technology: offshorewind, turbine_type: fixed}
      - technology: OffShoreWind
        detail: [OTRG8, OTRG9, OTRG10, OTRG11, OTRG12, OTRG13, OTRG14, OTRG15]
        supply_curve: offshorewind_floating_supply_curve.parquet
        profiles: offshorewind_floating_profiles.parquet
        cluster_keys: {technology: offshorewind, turbine_type: floating}
```

!!! warning "JSON resource groups for new-build resources are deprecated"
    New-build entries that use `resource_group` still work and log a
    deprecation warning. The packaged defaults use them until data releases
    ship supply curves.

### Supply curves

A supply curve is a Parquet or CSV table with one row per candidate site.
Column names are converted to snake case when read.

| Column | Required | Description |
| --- | --- | --- |
| `site_id` | Yes | Unique site identifier (unique within a zone set). |
| `region` | Yes | Base region the site delivers power to. |
| `capacity_mw` | Yes | Developable capacity. Sites with no capacity are dropped. |
| `profile_id` | No | The site's `site_id` in the profile file, when sites share profiles or use other ids. |
| `zone_set` | No | Zone set the row belongs to, selected with [`zone_set`](regions.md#zone_set). |
| `lcoe`, `interconnect_annuity`, `interconnect_capex_mw` | No | Costs. Clusters average them weighted by capacity. |
| `spur_miles`, `tx_miles`, `offshore_spur_miles`, ... | No | Distances, averaged the same way. |
| Any other column | No | Features for `renewables_clusters` filters, bins and groups. |

The profile file is tidy, with columns `site_id`, `time_index` and `value`,
and optionally `weather_year`. Its `site_id` matches the supply curve's
`profile_id`, or its `site_id` when there is no `profile_id`.

Cluster caches for supply curves are written under
`<input_folder>/cluster_assignments/supply_curves/`. Their key covers both
files' contents and the `zone_set` setting.

### Matching rules

- Names ignore case, spaces and underscores: `Offshore Wind Turbine`,
  `offshore_wind_turbine` and `OffshoreWindTurbine` are the same.
- An entry that names the detail wins over one with no `detail`.
- Names do not depend on the cost or heat rate source; costs and other
  parameters still come from the tables the settings point to.

### Errors

PowerGenome checks the merged registry before using it and raises an error if:

- one existing technology name is claimed twice, in one resource or two;
- two new-build entries tie for a match, either both with no `detail` or with
  a shared detail;
- a name is repeated within one `technology` or `detail` list;
- an entry has an unknown key, lacks `technology`, or does not name exactly one
  data source;
- a named data file cannot be found (reported by `powergenome validate`).

## Default resources

| Resource | Existing technologies | New-build technology (detail) |
| --- | --- | --- |
| `utilitypv` | Solar Photovoltaic, upv, pvb | UtilityPV |
| `landbasedwind` | Onshore Wind Turbine, wind-ons | LandbasedWind |
| `offshorewind` | Offshore Wind Turbine | OffShoreWind (any; OTRG1–7 and Class1–7 fixed; OTRG8–15 and Class8–15 floating) |
| `geothermal` | — | Geothermal (HydroBinary, HydroFlash, NFEGSFlash) |
| `hydro_conventional` | Conventional Hydroelectric | — |
| `hydro_run_of_river` | Run of River Hydroelectric | — |
| `hydro_reeds` | ReEDS classes hydd, hyded, hydend, hydnd, hydnpd, hydnpnd, hydsd, hydsnd, hydud, hydund | — |
| `hydropower` | — | Hydropower |
