# Changelog

All notable changes to this project will be documented in this file.

The format is based on Keep a Changelog (<https://keepachangelog.com/en/1.0.0/>),
and this project adheres to Semantic Versioning.

## [Unreleased]

### Added

- Transmission lines can have a different capacity in each direction. When the
  transmission capacity table has `<tx_value_col>_forward` (from `region_from`
  to `region_to`) and `<tx_value_col>_reverse` columns, such as
  `firm_ttc_mw_forward` and `firm_ttc_mw_reverse` in PowerGenome-data,
  `Network.csv` gets `Line_Max_Flow_MW` for the forward direction and a new
  `Line_Max_Flow_Reverse_MW` column for the reverse direction, the inputs GenX
  uses for asymmetric lines. Each model-region pair is one line, starting at the
  region listed first in `model_regions`; base-region rows that map to either
  orientation are combined, with their directions swapped as needed. A new
  `asymmetric_transmission` setting turns this off (`false`) or requires the
  directional columns (`true`); by default they are used when present. The
  fractional reinforcement limit (`tx_expansion_per_period`) and Macro's
  single line capacity use the average of the two directions, which equals the
  symmetric `firm_ttc_mw` value in PowerGenome-data.

### Changed

- `Network.csv` has one line per connected model-region pair, starting at the
  region listed first in `model_regions`, with or without directional capacity.
  Before, when base-region rows mapped to both orientations of a pair (for
  example, after combining regions), the pair became two lines, `A_to_B` and
  `B_to_A`, each with its own expansion limit. Those rows are now summed into
  one line, so total existing capacity is unchanged but the pair has one
  reinforcement limit and cost.

## [0.11.0] - 2026-12-16

### Added

- A `zone_set` setting names the zone set (complete set of base regions, such as
  ReEDS `z134` or `z90`) that `model_regions` and `region_aggregations` use.
  Resource group metadata with a `zone_set` column keeps only that zone set's
  rows, so one file can hold several zone sets even if they reuse region names.
  Metadata that holds several zone sets now raises an error unless `zone_set` is
  set, as does a `zone_set` the metadata lacks. Metadata with one zone set or no
  `zone_set` column is unaffected, and new-build cluster caches are keyed by the
  zone set only when it is set.
- Demand for a planning year that is not in the demand table is interpolated
  linearly, hour by hour, between the nearest earlier and later years in the
  table, so a table with 2030 and 2040 demand covers a 2035 planning year. The
  two years must hold non-null demand for the same regions and hours in the
  weather years used. If weather-year coverage differs, set `weather_year`
  explicitly to years available in both demand years and other hourly inputs. A
  planning year before the first or after the last year in the table raises an
  error that lists the years the table holds. The supplemental demand table is
  interpolated the same way when it has a `year` column; a planning year after
  its last year logs a warning and adds no supplemental demand.
- A warning now lists existing storage resources whose energy-to-power ratio
  (`Existing_Cap_MWh / Existing_Cap_MW`) falls outside the `Min_Duration` or
  `Max_Duration` assigned from the operational constraints table. GenX and Macro
  apply these bounds to total capacity, so such resources must retire capacity
  to meet them, or make the model infeasible when they cannot retire. For
  example, the ReEDS-based table sets 8-20 hours for pumped hydro, while several
  existing pumped hydro clusters report 4-76 hours (#546).
- The documentation covers PowerGenome-data release `2026.12.15.v1` (Zenodo
  records 25256662, 25256813 and 25256713). A new section in "Where data files
  go" lists the settings the release needs: `zone_set` for the existing resource
  groups and the plant-region map, which all hold both `z134` and `z90`; a
  `zone_set` filter on six other core tables; `weather_year`, since the data now
  covers 15 weather years (2007-2013
  and 2016-2023); and the demand table's new model years (2021 and every fifth
  year from 2025 to 2050) and scenario name (`EER2025_IRAlow`).

### Changed

- Multi-period Macro cases now enforce the planned retirement requirements that
  GenX enforces, so their objectives increase. For the TX-3-zone example the
  objective rises about 20% (2.021e10 to 2.432e10) because the previous output
  let capacity dispatch that GenX requires to be retired. The Macro writer now
  agrees with the GenX→Macro converted case to 0.0002% with no manual
  re-encoding of either side. Anyone comparing against saved Macro results from
  an earlier version should expect higher objectives.

### Fixed

- Cluster-assignment cache directory names longer than 255 UTF-8 bytes now use a
  short hash of the ordered, resolved `RESOURCE_GROUPS` paths, avoiding
  "File name too long" errors for long paths or lists of resource-group folders.
  Existing cache directory names within the limit are unchanged.
- Existing generators are no longer counted once per zone set when the
  plant-region map has a row for each zone set (as PowerGenome-data's
  `plant_region_map.csv` now does) and the settings do not pick one. A
  plant-region map with a `zone_set` column now follows the `zone_set` setting,
  like resource group metadata, and any `plant_id` still listed more than once
  raises an error, which `validate_powergenome` also reports. Before, a plant in
  a region name shared by two zone sets had its capacity counted twice without
  warning.
- Load profiles with several weather years are now always stacked in ascending
  weather-year order, with hours in `time_index` order within each year,
  matching distributed PV and resource profiles. Before, when `weather_year`
  was not set (or was an unsorted list), load could be stacked in a different
  order, silently pairing one year's load with another year's weather.
- Renewable clustering with `clustering_n_jobs` greater than 1 no longer fails
  with "DataManager not initialized" when resource group interconnection costs
  are converted to `target_usd_year`. Worker processes now rebuild the
  DataManager from the parent process configuration.
- Battery and HydroRes retirement floors were written to a
  `min_retired_capacity` column that Macro never reads for those asset types,
  so every storage retirement requirement was silently dropped. Macro's
  `Battery` and `HydroRes` parsers resolve the storage vertex and their edges
  through `storage_<key>` / `discharge_<key>` and have no bare-key fallback
  (unlike `ThermalPower`, `VRE` and `MustRun`, which do). These assets now
  write `discharge_min_retired_capacity` from `Min_Retired_Cap_MW` and
  `storage_min_retired_capacity` from `Min_Retired_Energy_Cap_MW`. In the
  TX-3-zone case this restores a 5423.2 MW battery retirement floor that the
  solved model had been ignoring entirely.
- Multi-period thermal retirement floors were capped at the resource's
  `Existing_Cap_MW`. That cap suits GenX, where the column is the capacity left
  at the end of the stage, but Macro's floor is cumulative against the capacity
  carried forward from the first period, so the cap relaxed the requirement by
  exactly the amount already retired. `min_retired_capacity` is now written
  unchanged, which makes Macro's accumulated track equal the cumulative
  retirement through each period. Three TX-3-zone gas units had been
  under-retired (3380→2396, 397→46.2, 1105→0 MW).
- MustRun assets omitted variable O&M, so Macro defaulted it to zero and
  must-run plants generated for free. `variable_om_cost` is now written from
  `Var_OM_Cost_per_MWh`, closing a $186,864 difference over two periods in the
  TX-3-zone case.
- Multi-stage Macro transmission limits now cap reinforcement per stage and
  total capacity separately, so additions can carry forward and accumulate.
  Limits below installed capacity disable new reinforcement instead of making
  the case infeasible. `--no-multi-period` retains the previous total-capacity
  rule for each stage without dropping any planning years.
- Run-of-river hydro no longer exports an energy retirement floor for its
  non-retirable storage component.
- Macro battery financing now uses component-specific keys for WACC, capital
  recovery period, and lifetime instead of falling back to Macro defaults.
- Macro now derives each stage's length from its own planning years instead of
  repeating the last period's length when stages have different durations.
- Resource-group discovery no longer treats a dataset bundle's `manifest.json`
  as a resource-group definition. `build_resource_clusters` skips files named
  `manifest.json` (case-insensitive, at any depth) under `RESOURCE_GROUPS`, so
  the PowerGenome-data bundle manifest can remain in the resource-group folder.
  Invalid resource-group definitions still raise a validation error.

### Performance

- `GeneratorClusters._assign_existing_profiles` now computes each resource group's
  profile once per base-region set instead of once per existing cluster. Existing
  generators are clustered within each region/technology, so every cluster of the same
  group previously re-scanned the profile source for coverage and re-read the full set
  of site profiles. The redundant work scaled with `num_clusters` (and with the number
  of individual units when a technology uses `num_clusters: ~`).

## [0.10.1] - 2026-11-17

### Fixed

- `load_settings` now expands a leading `~` to the user home directory for
  `data_location`, `input_folder`, `RESOURCE_GROUPS`, `RESOURCE_GROUP_PROFILES`,
  `EFS_DATA`, and `DISTRIBUTED_GEN_DATA`. Previously a path such as
  `data_location: ~/PowerGenome-data/data` was treated as relative and resolved
  inside the settings folder. `load_settings` also expands `~` in the settings
  path itself, and `run_powergenome` expands `~` in `-sf/--settings_file` and
  `-rf/--results_folder`, so the same path works in shells that leave `~`
  unexpanded (quoted arguments on macOS/Linux, native commands in Windows
  shells).

## [0.10.0] - 2026-11-16

### Added

- New `download_zenodo_data` command and `powergenome.zenodo` helper module for
  downloading PowerGenome data records from Zenodo. Identifiers may be a record
  ID, a DOI (including concept DOIs, which resolve to the latest version), a
  web or API URL, or a single-file URL. Downloads run concurrently, stream into
  `.part` files that resume with HTTP range requests, preserve relative
  subdirectories in file keys, skip already-complete files, and verify Zenodo's
  MD5 checksums. `--file` glob patterns select subsets, `--list-files` and
  `--dry-run` inspect a record without writing, and `-sf` reuses `data_location`
  from settings. A failed file is reported without aborting the rest of the
  record.
- New "Download Data from Zenodo" how-to guide and a full `download_zenodo_data`
  CLI reference section.
- New "Where Data Files Go" tutorial. It maps every DataManager table setting
  and direct `*_fn` input to its folder, explains the different resolution bases
  for `data_location`, `input_folder`, `RESOURCE_GROUPS`, and
  `RESOURCE_GROUP_PROFILES`, covers renewable group JSON and generated caches,
  and shows where outputs land. It also links the three PowerGenome-data Zenodo
  deposits used by the System Design tool (core inputs, renewable profiles, and
  existing renewable resource groups) and shows how `download_zenodo_data`
  fetches each of them, notes that `~` is not expanded in settings, and includes
  a duplicate-table exercise.
- Resource group interconnection costs are converted to `target_usd_year`. Site metadata
  (`interconnect_capex_mw` and `interconnect_annuity`, in the flexible `renewables_clusters`
  path and the legacy preclustered path) is adjusted with the CPI table using each row's
  `dollar_year` column, or the new optional `resource_group_dollar_year` setting when the
  column is absent. Without either, costs keep their original values and a warning is
  logged. Cluster cache keys now include both years, so changing them rebuilds the affected
  clusters. Settings-provided `interconnect_capex_mw` is unchanged and must already be in
  `target_usd_year` dollars.

### Changed

- Settings validation now requires `target_usd_year` and `resource_group_dollar_year`
  to be integer years. Booleans are rejected (`true` previously coerced to year 1),
  and every entry of a year-keyed dictionary is checked.
- Regional cost multiplier auto-generation no longer logs INFO messages when
  `cost_multiplier_region_map` / `cost_multiplier_technology_map` are omitted
  alongside `regional_cost_factor_table`. Auto-generating both mappings is the
  normal path, so the messages were noise on every run.

### Fixed

- `test_download_record_files_cancel_event_stops_streaming` no longer depends on
  thread scheduling. The test let whichever worker reached its first chunk set
  the shared cancel event, so the other worker was stopped either before it
  opened its `.part` file — the assertion then raised `FileNotFoundError` in CI
  — or inside the chunk loop, which is why the in-loop cancellation line was
  covered in some runs and missed in others and moved project coverage enough to
  fail `codecov/project` on an unrelated docs-only change. Cancellation now
  starts from a deterministic point: one worker reports that its `.part` file is
  open and holds its first chunk, and the other sets the event only after seeing
  that signal. Both cancellation checks are exercised on every run, and the test
  now asserts the exact partial bytes each worker leaves behind for a resume.
- Resource group site interconnection costs were previously used in whatever dollar year the
  resource group metadata was written in, while ATB resource costs were converted to
  `target_usd_year`. A single generator record could therefore mix dollar years.

## [0.9.0] - 2026-11-12

### Added

- DataManager table settings accept a list of configurations, stacked with
  `UNION ALL BY NAME`. A study can now add its own table next to a published one —
  for example `resource_cost_table: [technology_costs_atb.csv,
  custom_technology_costs.csv]` to model a technology the ATB table does not
  contain — instead of editing the shared source. Each entry may be a filename or
  a full table configuration with its own `columns`, `filters`, or `scenario`, and
  entries may resolve in different `data_location` folders. The "Add Custom
  Technologies" how-to now builds its new-technology example this way.
- A table configuration may also give `table_name` as a list of sources. Each
  source becomes a part of the same combined table and the configuration's
  `filters`, `columns`, and `scenario` are applied to every part, so shared
  configuration is written once:
  `demand_table: {table_name: [demand_west.parquet, demand_east.parquet], scenario: high_ev}`.
  Parts that need different configuration use the list-of-configurations form.
- Validation result cache so the Phase 1 (settings) and Phase 2 (data) validation checks can be skipped when nothing changed. Each run fingerprints the resolved settings, the validation code version, and — for Phase 2 — the size plus the first and last 1 MB of content of every data file backing a configured DataManager table (whole files are never hashed; profile sources can be multi-GB). When the fingerprint is unchanged, the previously stored results are replayed: warnings still print and cached errors still stop the run, but the checks are not recomputed, and the standalone `validate_powergenome` CLI additionally skips `initialize_data_manager()` (the pipeline still loads DataManager because it needs the tables). Cached results live in `<input_folder>/validation_cache/`; delete that folder to force re-validation. Enabled by default — disable with `use_validation_cache: false` in settings or the `--no-validation-cache` (`--force-validation`) flag on `run_powergenome` and `validate_powergenome`.

### Removed

- Dead demand-growth code: `add_load_growth` and `grow_historical_load` in `powergenome/load_profiles.py` had no callers (the call sites were already commented out), so load curves are now always read directly from the DataManager demand table. Their settings (`growth_scenario`, `load_eia_aeo_year`, `historical_load_region_map`, `future_load_region_map`, `alt_growth_rate`, `aeo_sector_map`, `default_load_year`, `regular_load_growth_start_year`) are still accepted but have no effect; the docs now say so. The tests for both functions were removed.
- `powergenome/eia_opendata.py`, whose only consumer was the removed `add_load_growth`.
- Never-imported modules `powergenome/cluster_method.py` (which also referenced `tech` before assignment), and `powergenome/pudl.py` / `powergenome/pudl_data.py`, which were byte-identical duplicates of each other. Raw PUDL data is now read through the DataManager.
- Unused functions: `GenX.add_emission_policies`, `GenX.network_line_loss`, `GenX.network_reinforcement_cost`, `GenX.calculate_partial_CES_values`, `GenX.check_min_power_against_variability`, `GenX.calc_emissions_ces_level`, `GenX.fix_min_power_values`, `load_profiles.calc_dg_capacity_method`, `load_profiles.calc_dg_frac_load_method`, `external_data.load_user_genx_settings`, `external_data.load_user_tx_costs`, `external_data.insert_user_tx_costs`, `financials.MonthlyCPI`, `load_construction.CreateOutputFolder`, `util.find_centroid`, `util.remove_leading_zero`, `util.prepend_db_to_tables`, `util.download_save`, `resource_clusters.build_tree`, `resource_clusters.group_rows`, and `resource_clusters.prune_tree`, together with their tests. Selecting which generators to cluster with `build_tree`/`prune_tree` has not been reachable for some time. The `tx_line_loss_100_miles` setting lost its only consumer with `network_line_loss` and is now documented as legacy.
- The `notebooks/` example notebooks, which are moving to a separate repo; this one ships the `powergenome` package. Their references are gone too: the README notebook section, the `!/notebooks/*` exception in `.gitignore`, the `[jupyter]` extra on the dev `black` pin, and `jupyterlab` / `nb_conda_kernels` from `environment.yml`. Notebooks supplied by users are still ignored by git.

### Changed

- Pandas 3.x is now supported: the dependency range is `pandas>=2.2,<4` (previously `pandas>=2.2,<3`). Code that relied on pandas 2 behavior was updated for copy-on-write, the new default `str` dtype, and pandas 3's stricter rejection of lossy in-place dtype upcasts (e.g. assigning floats into integer columns). Pandas 2 silently downcast all-numeric `object` columns in `fillna` (deprecated in 2.2, removed in 3.0); the places that depended on it now call `infer_objects()` explicitly, most importantly the tag/cost columns of the generator table, which were left as `object` on pandas 3 and therefore skipped by `create_policy_df`, dropping the `resources/policy_assignments/Resource_*.csv` files from the output. Policy columns are now selected by name rather than by dtype, `filter_empty_columns` treats plain string columns alike across versions (`object` on pandas 2, the new `str` dtype on pandas 3) instead of using the dtype selector that pandas 3 deprecates, and the resulting inputs are identical to the pandas 2 output for the test system and the example systems, apart from last-digit floating point noise in `Hydro_Energy_to_Power_Ratio` (at most ~1e-14 relative) because pandas 3 hands `DataFrame.mean` a column-major buffer and the pairwise sum then differs in its final bits. Existing pandas 2 installs are still supported and produce the same output as before.
- `run_powergenome`'s `--multi-period`/`-mp` flag now enables multi-period output instead of disabling it. Multi-period output was already the default, so runs that omit the flag produce the same inputs as before; scripts that passed `--multi-period` to omit the `Min_Retired_*` requirements and multi-stage transmission fields should use the new `--no-multi-period` flag. The two flags are mutually exclusive, and the notice logged in disabled mode now names what is omitted instead of pointing at a version number.
- The test suite no longer depends on `hypothesis`. Property-based fuzz tests in `tests/renewable_cluster_test.py` are now deterministic parametrized cases that cover the same input space (every binning combination, weighted and unweighted, degenerate series, and `n_clusters` below/at/above the number of sites), and the generator fixtures in `tests/test_generators.py` build their data lazily. `hypothesis` is dropped from the `dev` extra and `environment.yml`, and the full suite runs in about 22s.
- The Phase 2 new-resource cost-year check indexes the `resource_cost` table once by `(technology, tech_detail, cost_case)` instead of rescanning the whole table with three row masks for every entry in `new_resources`. At ATB scale (~1M rows, 60 new resources) the check drops from ~4.8 s to ~0.2 s; warnings and their wording are unchanged, and planning-period ranges are now built once per check rather than once per resource and period.
- Renewable agglomerative clustering skips hierarchical tree construction when a group requests one cluster (including nonpositive counts normalized to one). Profile and numeric-feature inputs are still validated, and cluster labels and existing warnings are unchanged; this avoids pairwise clustering work and memory for single-cluster groups.
- Retirement guidance in the docs and in the multi-period retirement error now points at the `retirement_year` column of the generation input data, which is what controls existing-generator retirements. The age-based retirement settings `retirement_ages`, `additional_retirements`, and `cluster_with_retired_gens` have no live code path — the `label_retirement_year` function that read them was removed some time ago — so they are dropped from the example systems, the test settings, and `example_systems/settings_documentation.md`, together with the commented-out remains of that function. Set `retirement_year` in the generation input data instead.
- Settings fingerprints canonicalize set-valued and set-derived list settings (e.g. `generator_columns`) so validation cache keys are stable across Python processes (string hash randomization previously reordered them on every run).

### Fixed

- Resource-column filtering now ignores missing values before testing truthiness instead of filling every column with numeric zero, which is incompatible with nullable string, Boolean, and categorical columns. Profile-based `Min_Power` adjustments also accept fractional minima when configured minimum-power values are all integers, avoiding pandas 3's lossy-assignment error.
- Distributed generation inputs and model tag columns no longer change order from run to run. `get_distributed_gen_capacity` de-duplicated the base regions it queries with `list(set(...))`, and `add_resource_tags` created the tag columns by iterating a set; set iteration follows string hashing, which is randomized per Python process, so the distributed generation resource rows and the tag-derived output columns (e.g. `Reg_Max`/`Rsv_Max`, `Min_Cap_*`) were shuffled between runs. Both now keep a stable order, which makes complete runs reproducible byte for byte and run logs easier to diff. The model tag columns that `add_model_tags_to_gen_columns` appends to `generator_columns` are ordered the same way, so the `generator_columns` list in the settings dumped next to the inputs no longer changes order between runs.
- `new_resources` entries with unquoted numeric keys (e.g. `[Wind, 1, Moderate, 100]`) now match the cost and heat rate tables the same way as quoted ones. YAML turns these into numbers, which previously reached DuckDB and pandas unchanged: DuckDB could raise a `ConversionException`, and text keys like `"2030"` matched in SQL but not in the later pandas lookup, silently producing a resource with no costs. `technology`, `tech_detail`, and `cost_case` are now compared as text in the cost and heat-rate lookups, the `resource_modifiers` masks, and the Phase 2 cost-year check; a quoted `1.5` also no longer rounds to match an integer row of `2`.
- Missing existing-resource availability profiles now use one demand-relative budget per model region instead of crashing on empty hydro profiles or silently assigning constant availability when resource groups/regional metadata are absent (#497). The configurable `existing_resource_profile_fallback_max_demand_fraction` defaults to `0.005` of unrounded mean pre-DG demand: affected operating capacity at or below the budget warns and receives availability 1.0; larger totals error. The check combines profile-backed technologies (including wind and solar), counts actual existing capacity rather than resource metadata potential, and leaves explicitly profile-free groups and new builds unchanged. Gross demand is shared with final-load construction and loaded lazily for generator-only runs when needed. Coverage checks key on the requested site IDs (so integer metadata IDs match string profile IDs), treat an hour missing from every site and wide sources covering only other regions as missing coverage instead of complete or malformed data, and validate nonfinite values in present columns before reporting missing sites. Affected generators with no model region are rejected instead of being skipped by the per-region budget.
- Existing units with a blank `retirement_year` are no longer silently dropped from the model. Retirement status was decided with `retirement_year > end_year`, and a comparison against a missing value is always `False`, so a unit with no planned retirement was labelled neither operating nor retired: its capacity disappeared from `Existing_Cap_MW` and no `Min_Retired_*` requirement was written for it. This mattered for real data — `planned_generator_retirement_year` from EIA-860/PUDL is blank for most units (180 of the 194 rows in `tests/data/generators_eia860.csv`) — and the convention only survived because the maintained generator tables fill blanks with far-future years. `label_retired_gens` now reads a missing value as "no planned retirement", so the unit operates through every period; the blank is left in place rather than filled with a sentinel so retirement queries still report nothing. A generation table without a `retirement_year` column at all (documented as optional) previously raised `KeyError: 'retirement_year'`; it is now treated the same way and reported with a warning. PowerGenome logs how many units have no retirement year.
- Multi-period (multistage) runs no longer write retirement requirements that GenX cannot satisfy, which made the model infeasible (`Status: INFEASIBLE` with `MinRetiredCapRequirement` violated by a tiny amount). `Existing_Cap_MW`/`Existing_Cap_MWh` are rounded to one decimal place while `Min_Retired_Cap_MW`/`Min_Retired_Energy_Cap_MW` were rounded to three, so the retirements required across the later periods of a case could add up to slightly more than the capacity available in the first period (e.g. 1000.04 rounding to 1000.0 available against 600.02 + 400.02 = 1000.04 required). Retirement requirements are now floored — never rounded — to the precision GenX uses for the matching capacity column, so the parts can no longer exceed the whole (`powergenome.GenX.floor_retirement_requirements`, applied with the other multi-period transformations).
- The first planning period of every case now writes zeros for the `Min_Retired_*` columns. It previously tracked the first *iteration* of the year/case loop instead of each case's first period, so with more than one case in a run every case except the first asked GenX to retire capacity that its own first period still needed.
- Multi-period runs now stop with a descriptive error when a planning period requires retiring more capacity than a resource had available in the case's first period, or requires retiring a resource that is not in the first period at all, instead of leaving the user to debug an infeasible GenX model. `powergenome.GenX.check_retirement_budget` tracks each case's remaining capacity across periods; the message names the offending resources and points at the `retirement_year` column of the generation input data and `region_wind_pv_cap_fn`, the usual causes.
- Documentation examples corrected to match the actual settings schema. Removed the nonexistent `atb_cost_case`, `default_growth_rate`, `distributed_gen_values`, `max_network_reinforcement_mw`, `tx_expansion_per_mw`, `enforce_constraints`, `retirement_ages`, and `atb_modifiers` settings from the docs, and the nonexistent `--num_workers` and `--filter` CLI flags. Corrected `renewable_clusters` to `renewables_clusters`, documented the `resource_modifiers` short-name + `technology`/`tech_detail` format, the `tx_expansion_per_period`/`tx_expansion_mw_per_period` transmission expansion settings, and the `growth_scenario`/`alt_growth_rate` demand-growth settings. Marked the legacy `new_gen_not_available` setting as validated-only (not applied) and the `new_gen_not_available` region-restriction guidance as ineffective.
- Hourly renewable and hydro profiles built from resource groups with more than one site are now shifted from UTC correctly. `ResourceGroup.get_clusters` called `np.roll` without an `axis`, which flattened the site-by-hour array and rolled it as one long series, so the first or last `utc_offset` hours of each site's profile came from the neighbouring site. Each site is now rolled within its own profile before clusters are averaged. This affects preclustered new-build renewables and existing VRE/hydro profiles in model regions that contain more than one site, and changes only the boundary hours of those profiles. The renewable cluster cache key now also includes the weather year, whether the clusters were preclustered, and a profile-transform version (`powergenome.new_build.PROFILE_TRANSFORM_VERSION`), so caches written with the old roll are regenerated once instead of silently reused, and preclustered and site-assignment caches no longer share file names. The readable name in `hash_map.csv` now includes the weather year as well.
- Time-specific supplemental demand is now added to the correct hours when demand response load is also added from `demand_response_fn`. `add_demand_response_resource_load` added 1 to a time index that was already 1-based, so when `add_supplemental_demand` later aligned rows by `time_index` (the user-supplied load path), hour 1 received nothing and every other value landed one hour early. The time index is now left unchanged. Hourly load was otherwise unaffected because later steps align by position.

## [0.8.0] - 2026-09-01

### Added

- Optional MacroEnergy.jl (Macro) simpleCSV input output mode. When enabled (via the `macro_output: true` setting or the `run_powergenome` `--macro` flag), PowerGenome writes Macro-format case inputs (only the `simpleCSVinputs` format) in addition to the default GenX `Inputs/Inputs_pN` files. Outputs match the `macroenergy/MacroEnergyExamples.jl/examples/multisector_3zone_simpleCSVinputs` structure: a top-level `system_data.json`, `assets/` asset CSVs (thermal, VRE, storage, hydro, must-run, transmission), and `system/` + `settings/` support files (demand, availability, fuel prices, period map, locations/commodities/nodes/time data/macro settings). The semantic GenX-to-Macro mapping follows `EmilDimanchev/GenX_to_Macro`; cross-sector assets (hydrogen, liquid fuels) are not yet emitted.
- Simultaneous GenX and Macro output from a single `run_powergenome` call. GenX remains the default output format (`genx_output` defaults to `true`), and enabling Macro no longer disables GenX: write both formats at once with the `--macro --genx` flags or `macro_output: true` + `genx_output: true` settings. Set `genx_output: false` (with Macro on) for Macro-only output — or, from the CLI alone, `--macro --no-genx`, which disables GenX even if a settings file sets `genx_output: true`. The `--macro`/`--genx`/`--no-genx` flags and `macro_output`/`genx_output` boolean settings are all case-insensitive (`--Macro`/`--GENX`/`--No-GenX`; `"True"`/`"TRUE"` values). Writing both formats in one run reuses the shared data processing and is faster than running PowerGenome once per model.
- Macro CO2/CCS support. Generators with a `CO2_Capture_Fraction` > 0 (e.g. CCS-equipped NGCC) are written as `ThermalPowerCCS` assets that split emissions into a residual flow to the capped CO2 sink (`emission_rate = (1 - capture_fraction) x full rate`, matching GenX's post-capture `CO2` coefficient) and a captured flow on `edges--co2_captured_edge--end_vertex=co2_sink_injection` (a location-less `CO2Captured` sink node, so captured CO2 does not count toward the caps — mirroring GenX's captured-emissions handling). CO2 caps are now ingested from GenX's mass-cap schema (`CO_2_Cap_Zone_<n>` flags + `CO_2_Max_Mtons_<n>`), creating one `co2_sink_<n>` per cap with RHS = sum of flagged-zone maxima and pointing each in-zone thermal generator at the cap that flags it.
- Multistage (multi-period) Macro simpleCSV output. In a multi-period PowerGenome case, each planning period is written as one Macro stage, matching the multistage `GenX_to_Macro` conversion (`lbonaldo/GenX_to_Macro`, `lb/multistage` branch): `system_data.json` contains a `case` array with one entry per period (`assets/assets_N/`, `system/time_data_N.json`, `system/nodes_N.json`, etc., sorted by period), plus a `settings/case_settings.json` with `PeriodLengths` (one entry per stage), `DiscountRate`, and `SolutionAlgorithm`. Financial attributes (`wacc`, `capital_recovery_period`, `lifetime`, `min_retired_capacity`) are emitted on thermal, VRE, storage, hydro, and must-run assets (read from the equivalent GenX columns when present).
- Macro hydro reservoir constraints now match GenX. The hydropower writer enables `StorageCapacityConstraint`, `StorageMaxDurationConstraint`, and `StorageChargeDischargeRatioConstraint` on the reservoir storage edge (bounding stored energy by `Hydro_Energy_to_Power_Ratio` x capacity, per GenX's `cHydroMaxEnergy` for known-capacity reservoirs) and `discharge_constraints--StorageDischargeLimitConstraint` on the discharge edge (mirroring GenX's `cHydroMaxOutflow`: discharge cannot exceed prior-hour storage), consistent with the reference `GenX_to_Macro` converter. This closes a parity gap where Macro shed far less unserved energy than GenX for hydro-heavy systems.
- Simplified capacity reserve credit specification with `capacity_reserve_values` and auto-expansion. Users can now specify technology credits in a flat format (single constraint) or nested format (multiple constraints) that automatically populate `regional_tag_values`, reducing configuration boilerplate for complex multi-constraint systems. Explicit `regional_tag_values` entries take precedence, allowing mixed automatic and manual specification.
- weather_year filter support for renewable generation profiles (tidy format). Accepts a single int or a list of ints; when multiple years are provided, profiles are concatenated and a continuous per-site time_index is rebuilt.
- weather_year filter support for hourly demand profiles. When present, demand is filtered to the requested year and the per-region time_index is rebuilt to be sequential starting at 1.
- Supplemental demand (`supplemental_demand_table`) region names may now be either a base region or a model region; base-region names are mapped to their aggregated model region automatically.
- Supplemental demand coverage validation: when the supplemental table has a `weather_year` column and the load data's weather years are known, every weather year must be covered by a specific-year row or an `all` row, otherwise a descriptive error is raised.
- Comprehensive distributed generation (DG) test suite covering capacity interpolation/extrapolation, multi-weather-year profiles, aggregation, timezone shifting, and hourly generation.
- Comprehensive error handling test suite for `_parse_interconnect_capex` covering all TypeError, ValueError, and KeyError paths (9 distinct error conditions validated).
- Interpolation/extrapolation summary logging for DG capacity: single consolidated message listing regions interpolated, backward/forward extrapolated, exact matches, and missing.
- Flexible interconnection cost setting `interconnect_capex_mw` supporting scalar, technology-only, region-only, region->technology, and technology->region nested mappings with shortest-first substring precedence.
- Automatic annuity calculation for existing rows that already have a non-zero `interconnect_capex_mw` but zero/blank `interconnect_annuity`.
- Partial-year fill for DG capacity: when some regions have the requested year and others do not, interpolate/extrapolate only the missing regions.
- Auto-generation of regional cost multiplier mappings: `cost_multiplier_region_map` and `cost_multiplier_technology_map` are now optional. When not provided, the system automatically creates mappings using substring matching between new resource names and regional cost factor technologies.
- Validation that all technologies in `new_resources` are covered by regional cost corrections with appropriate warnings/info messages.
- Support for aggregated regions in regional cost multipliers: when a model region aggregates multiple base regions, the average cost multiplier across base regions is used.
- Simplified fuel workflow: automatic aggregation of base region fuel prices for aggregated regions when `region_aggregations` is defined without `fuel_region_map`.
- Full fuel names automatically constructed as `{region}_{scenario}_{fuel}` (e.g., `CA_N_reference_coal`) when legacy mapping parameters are not provided.

### Changed

- File hashing for renewable cluster cache keys (`calculate_file_hash`) is now memoized within a top-level run and uses 1 MB read blocks. Previously each of the 16+ regions re-hashed the full multi-GB profile parquet files, spending >80% of a warm-cache pipeline run (~4.4 min of a 5.5 min run) re-reading tens of gigabytes. Hashes are keyed on path + mtime + size and are reset at the start of each `run_powergenome` invocation so modified files are still detected.
- Large tidy profile reads (renewable resource profiles, demand) now reshape to wide inside DuckDB (`read_tidy_profiles_wide`) instead of loading the full tidy file into pandas and calling `DataFrame.pivot`. For single weather-year loads an ordered single-thread scan writes directly into a pre-allocated NumPy plate (bounded peak memory, preserves the source value dtype such as `float32`); multi-year concatenation and non-integer site ids fall back to a SQL `PIVOT` that is chunked by site (default 5000 sites per slice) so the fallback's peak memory is bounded too (an unbounded PIVOT measured >50 GB for ~69k sites). This keeps peak memory well under ~8 GB and removes the superlinear pivot cost for tens of thousands of sites.
- Macro output model-run settings and fallbacks are now user-configurable instead of hard-coded. `settings/case_settings.json` reads `macro_discount_rate`, `macro_solution_algorithm`, and `macro_period_lengths`; `settings/macro_settings.json` reads `macro_constraint_scaling`, `macro_write_subcommodities`, `macro_auto_create_nodes`, and `macro_auto_create_locations`; the non-served-demand fallback reads `macro_default_max_nsd` and `macro_default_voll`; and the missing-fuel price fallback reads `macro_default_fuel_price`. A commented example `macro.yml` is included in `tests/test_system/settings/`, and all options are documented in `example_systems/settings_documentation.md`. Existing behavior is unchanged when these keys are absent.
- Macro output period lengths (`PeriodLengths` in `case_settings.json`) are now derived from PowerGenome's planning-period definitions (`model_periods`, or the paired `model_first_planning_year` / `model_year`; each inclusive span) instead of defaulting to one year per stage. An explicit `macro_period_lengths` still overrides the derived values.
- Macro output: the non-served-demand fallback value of lost service now defaults to `$10000/MWh` (was `$5000/MWh`) when no `demand_segments_voll.csv` is provided.
- Macro output: NSD prices now match GenX's `pC_D_Curtail` exactly. Each Non-Served-Demand segment is priced as `Cost_of_Demand_Curtailment_per_MW × Voll[1]` (GenX's formula), instead of the stale informational `$/MWh` column. Raising the base `Voll` value in `demand_segments_voll.csv` now propagates to Macro NSD pricing identically to GenX (verified end-to-end: NSE/NSD MWh and cost match exactly at Voll=10000).
- Macro output: transmission `powerlines.csv` now includes the financial attributes `wacc`, `capital_recovery_period`, and `lifetime` when the GenX network dataframe carries `WACC`/`Capital_Recovery_Period` columns (written in multi-period mode). GenX provides no per-line transmission `Lifetime`, so `lifetime` falls back to `capital_recovery_period` to avoid Macro treating lines as 1-year assets. `min_retired_capacity` is also emitted when `Min_Retired_Cap_MW` is present.
- Macro output: VRE, storage-discharge, hydro-discharge, and must-run asset `capacity_size` are now written as 1.0 (matching the reference `GenX_to_Macro` converter, which hardcodes these to 1.0 because GenX treats them as continuous resources). Thermal `capacity_size` continues to use the generator's `Cap_Size`, as in the reference converter.
- Macro hydro output: `inflow_can_retire` is set from the generator's Can_Retire flag, `discharge_can_expand` from New_Build, and `storage_can_expand`/`storage_can_retire` from New_Build/Can_Retire ANDed with a known-capacity check (`Hydro_Energy_to_Power_Ratio > 0`). `storage_charge_discharge_ratio` is written as the constant 1.0 and `discharge_capacity_size` as 1.0, matching the reference converter.
- BREAKING: Standardized renewable generation profile inputs to tidy format only. Legacy wide-format (one column per site) is no longer supported. Tidy schema is site_id, time_index, value, and optional weather_year.
- Profile IO refactored to use the centralized DataManager loader (DNF filters + column projection) to avoid full-file reads of large tidy files; no pre-scan is performed. A warning is issued if requested weather_years are unavailable.
- Site identifiers are no longer coerced to strings during profile loading and clustering; native types are preserved end-to-end.
- Renewable cluster cache keys now include weather_year to avoid cross-year reuse.
- DG profiles timezone offset semantics: a negative `tz_offset` now shifts earlier hours later in the array (e.g., `tz_offset = -2` makes hour 3 match the original hour 1).
- DG profiles across multiple weather years now build a unique sequential `time_index` across (weather_year, time_index) pairs and reset the index to start at 1.
- DG profile aggregation uses capacity-weighted averages and requires a `model_year`. Aggregation now validates that capacity exists for all declared component regions.
- BREAKING: Refactored `calculate_transmission_inv_cost` and `add_transmission_inv_cost` to use explicit arguments instead of a monolithic `settings` dictionary. The function now extracts WACC and capital recovery years directly from dataframe columns (`wacc_real`, `cap_recovery_years`) for annuity calculations. Update call sites accordingly (see settings docs for examples). Legacy spur mileage logic only used when `interconnect_capex_mw` is not provided.
- Existing `interconnect_capex_mw` values are preserved (never overwritten); annuities are now computed for both newly assigned and pre-existing capex rows lacking `interconnect_annuity`.
- Hourly DG generation now passes `year` into profile loading to ensure correct capacity-weighted aggregation without relying on global settings state.
- Regional cost multiplier application now supports automatic averaging for aggregated regions and provides better logging for technologies without explicit mappings.
- Fuel price workflow simplified: legacy AEO mapping parameters (`fuel_series_scenario_names`, `fuel_series_names`, `fuel_series_region_names`, `fuel_region_map`) are now optional. When not provided, fuel prices are expected directly in the fuel price table for all base regions, and PowerGenome automatically averages base region prices for aggregated regions.

- Supplemental demand is now applied at the base load-data stage (long format) inside `make_load_curves`, before per-weather-year hours are renumbered 1..N and before base regions are aggregated. The old wide-format block-tiling approach (which assumed every weather year had `hours_per_year` hours) has been removed; `weather_year: all` rows now expand to one copy per weather year actually present in the load data, so leap years and other unequal-length weather years are handled correctly.
- Supplemental demand is no longer applied at the end of `make_final_load_curves` for the standard load pipeline; it is applied inside `make_load_curves` instead. The user-supplied WIDE load path (`load_usr_demand_profiles`) still gets supplemental demand applied in wide format, but weather-year-specific rows are rejected there with a descriptive error.

### Deprecated

- `transmission_investment_cost` (spur/offshore/tx mileage-based logic) is deprecated. Provide `interconnect_capex_mw` instead. Legacy logic will emit warnings and be removed in a future release.

### Removed

- Support for wide-format generation profile files (CSV/Parquet with one column per site). All generation profiles must now be in tidy format.

### Security

- None.
