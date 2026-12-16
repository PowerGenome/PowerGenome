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

### `existing` entries

| Key | Description |
| --- | --- |
| `technology` | One name or a list of names from the generators table's `technology` column. |
| `resource_group` | Keys that select one resource group in `RESOURCE_GROUPS`. PowerGenome adds `existing: true`. |

An existing generator cluster whose technology no entry claims keeps the
dispatchable default (no profile).

### `new_build` entries

| Key | Description |
| --- | --- |
| `technology` | One name or a list of names, matched against the technology part of a new-build name. |
| `detail` | Optional. One name or a list, matched against the detail part. With no `detail`, the entry matches every detail. |
| `resource_group` | Keys that select a resource group in `RESOURCE_GROUPS`. PowerGenome adds `existing: false`. |

New-build names have the form `<technology>_<detail>_<cost_case>`, as built
from [`new_resources`](new-build.md#new_resources). The detail still picks the
cost row; it does not choose sites or profiles beyond selecting the entry.

A [`renewables_clusters`](new-build.md#renewables_clusters) entry applies to a
new-build technology when it repeats every key of the matched entry's
`resource_group`. For example, `OffShoreWind_OTRG3_Moderate` matches the
default entry with `resource_group: {technology: offshorewind, turbine_type:
fixed}`, so its clusters need `technology: offshorewind` and
`turbine_type: fixed`.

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
- an entry has an unknown key or lacks `technology` or `resource_group`.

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
