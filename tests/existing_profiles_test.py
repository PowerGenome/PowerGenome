"""Existing variable resource profiles read from region profile files."""

import logging
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from powergenome.existing_profiles import (
    fleet_weights,
    read_region_profiles,
    weighted_profile,
)
from powergenome.generators import GeneratorClusters
from powergenome.resource_clusters import ResourceGroup
from powergenome.variable_resources import (
    ExistingEntry,
    VariableResourceError,
    get_registry,
    resolve_profile_path,
)

HOURS = 24


def tidy(region, value, zone_set=None, years=(2012, 2013), hours=HOURS):
    rows = []
    for y in years:
        for t in range(1, hours + 1):
            v = value(y, t) if callable(value) else value
            rows.append(
                {"region": region, "weather_year": y, "time_index": t, "value": v}
            )
    df = pd.DataFrame(rows)
    if zone_set is not None:
        df.insert(0, "zone_set", zone_set)
    return df


@pytest.fixture
def two_zone_sets(tmp_path):
    """z134 and z90 in one file; both use region name 'p10'."""
    df = pd.concat(
        [
            tidy("p10", 0.2, "z134"),
            tidy("p11", 0.4, "z134"),
            tidy("p10", 0.7, "z90"),
        ],
        ignore_index=True,
    )
    path = tmp_path / "hydro_conventional.parquet"
    df.to_parquet(path)
    return path


class TestReadRegionProfiles:
    def test_zone_set_selects_rows(self, two_zone_sets):
        profiles, missing = read_region_profiles(
            two_zone_sets, ["p10", "p11"], zone_set="z134", weather_year=2012
        )
        assert list(profiles.columns) == ["p10", "p11"]
        np.testing.assert_allclose(profiles["p10"], 0.2)
        np.testing.assert_allclose(profiles["p11"], 0.4)
        assert missing == {}

    def test_region_name_shared_by_two_zone_sets(self, two_zone_sets):
        z134, _ = read_region_profiles(two_zone_sets, ["p10"], "z134", 2012)
        z90, missing = read_region_profiles(two_zone_sets, ["p10", "p11"], "z90", 2012)
        np.testing.assert_allclose(z134["p10"], 0.2)
        np.testing.assert_allclose(z90["p10"], 0.7)
        assert missing == {"p11": "No profile rows"}

    def test_several_zone_sets_need_the_setting(self, two_zone_sets):
        with pytest.raises(ValueError, match=r"holds zone sets \['z134', 'z90'\]"):
            read_region_profiles(two_zone_sets, ["p10"])

    def test_unknown_zone_set(self, two_zone_sets):
        with pytest.raises(ValueError, match="zone_set 'z54' is not in"):
            read_region_profiles(two_zone_sets, ["p10"], zone_set="z54")

    def test_one_zone_set_needs_no_setting(self, tmp_path):
        path = tmp_path / "p.parquet"
        tidy("p10", 0.3, "z134").to_parquet(path)
        profiles, _ = read_region_profiles(path, ["p10"], weather_year=2013)
        np.testing.assert_allclose(profiles["p10"], 0.3)

    def test_file_without_zone_set_is_used_as_is(self, tmp_path):
        path = tmp_path / "p.csv"
        tidy("p10", 0.3).to_csv(path, index=False)
        profiles, _ = read_region_profiles(path, ["p10"], zone_set="z134")
        # Both weather years are joined when none is chosen.
        assert len(profiles) == 2 * HOURS

    def test_weather_years_join_in_requested_order(self, tmp_path):
        path = tmp_path / "p.parquet"
        tidy("p10", lambda y, t: y - 2012.0).to_parquet(path)
        profiles, _ = read_region_profiles(path, ["p10"], weather_year=[2013, 2012])
        np.testing.assert_allclose(profiles["p10"][:HOURS], 1.0)
        np.testing.assert_allclose(profiles["p10"][HOURS:], 0.0)

    def test_missing_weather_year(self, tmp_path):
        path = tmp_path / "p.parquet"
        tidy("p10", 0.3).to_parquet(path)
        with pytest.raises(ValueError, match=r"weather years \[2019\]"):
            read_region_profiles(path, ["p10"], weather_year=2019)

    def test_incomplete_region_is_missing(self, tmp_path):
        path = tmp_path / "p.parquet"
        df = pd.concat([tidy("p10", 0.3), tidy("p11", 0.3)])
        df = df.loc[~((df.region == "p11") & (df.time_index == 5))]
        df.to_parquet(path)
        profiles, missing = read_region_profiles(path, ["p10", "p11"])
        assert list(profiles.columns) == ["p10"]
        assert missing == {"p11": "Incomplete hourly profile coverage"}

    @pytest.mark.parametrize(
        "change,message",
        [
            (lambda df: df.drop(columns="region"), "missing columns"),
            (lambda df: pd.concat([df, df.head(1)]), "Duplicate"),
            (lambda df: df.assign(value=np.inf), "finite"),
        ],
    )
    def test_malformed_files(self, tmp_path, change, message):
        path = tmp_path / "p.parquet"
        change(tidy("p10", 0.3)).to_parquet(path)
        with pytest.raises(ValueError, match=message):
            read_region_profiles(path, ["p10"])


def test_fleet_weights_fall_back_to_all_units_when_none_operate():
    units = pd.DataFrame(
        {"region": ["a", "b"], "capacity_mw": [1.0, 3.0], "operating": [False] * 2}
    )
    assert fleet_weights(units, ["a", "b"]).to_dict() == {"a": 1.0, "b": 3.0}
    assert fleet_weights(units.assign(capacity_mw=0), ["a", "b"]) is None
    assert fleet_weights(None, ["a"]) is None


def test_weighted_profile_needs_a_profiled_region():
    with pytest.raises(ValueError, match="None of the weighted regions"):
        weighted_profile(pd.DataFrame({"a": [1.0]}), {"b": 1})


class TestResolveProfilePath:
    def entry(self, name, base_dir=None):
        return ExistingEntry("hydro", ("x",), profiles=name, base_dir=base_dir)

    def test_registry_file_folder_first(self, tmp_path, monkeypatch):
        monkeypatch.setitem(
            __import__("powergenome.params").params.SETTINGS,
            "RESOURCE_GROUP_PROFILES",
            None,
        )
        (tmp_path / "a").mkdir()
        (tmp_path / "b").mkdir()
        (tmp_path / "a" / "p.parquet").touch()
        (tmp_path / "b" / "p.parquet").touch()
        settings = {"RESOURCE_GROUP_PROFILES": [tmp_path / "b"]}
        assert resolve_profile_path(
            self.entry("p.parquet", tmp_path / "a"), settings
        ) == (tmp_path / "a" / "p.parquet")
        assert resolve_profile_path(self.entry("p.parquet"), settings) == (
            tmp_path / "b" / "p.parquet"
        )

    def test_absolute_and_not_found(self, tmp_path):
        (tmp_path / "p.parquet").touch()
        assert resolve_profile_path(self.entry(str(tmp_path / "p.parquet"))) == (
            tmp_path / "p.parquet"
        )
        with pytest.raises(FileNotFoundError, match="'q.parquet'.*'hydro'"):
            resolve_profile_path(
                self.entry("q.parquet"), {"RESOURCE_GROUP_PROFILES": tmp_path}
            )


class TestRegistryFiles:
    def test_files_and_mappings_merge_in_order(self, tmp_path):
        fragment = tmp_path / "data" / "variable_resources.yml"
        fragment.parent.mkdir()
        fragment.write_text(
            "variable_resources:\n"
            "  hydro_conventional:\n"
            "    existing:\n"
            "      technology: [Conventional Hydroelectric]\n"
            "      profiles: hydro_conventional.parquet\n"
            "  geothermal:\n"
            "    existing:\n"
            "      technology: Geothermal\n"
            "      profiles: geothermal.parquet\n"
        )
        registry = get_registry(
            {"variable_resources": [str(fragment), {"geothermal": None}]}
        )
        entry = registry.match_existing("Conventional Hydroelectric")
        assert entry.profiles == "hydro_conventional.parquet"
        assert entry.base_dir == fragment.parent
        assert registry.match_existing("Geothermal") is None
        # Untouched defaults keep no folder.
        assert registry.match_existing("Solar Photovoltaic").base_dir is None

    def test_bare_mapping_file(self, tmp_path):
        fragment = tmp_path / "vr.yml"
        fragment.write_text(
            "geo:\n  existing: {technology: Geothermal, profiles: g.parquet}\n"
        )
        registry = get_registry({"variable_resources": fragment})
        assert registry.match_existing("geothermal").resource == "geo"

    def test_file_must_hold_mapping(self, tmp_path):
        fragment = tmp_path / "vr.yml"
        fragment.write_text("- a\n")
        with pytest.raises(VariableResourceError, match="must hold a mapping"):
            get_registry({"variable_resources": str(fragment)})


def make_assigner(tmp_path, results, all_gens=None, settings=None):
    cls = GeneratorClusters.__wrapped__
    instance = cls.__new__(cls)
    instance.settings = {
        "region_aggregations": {"SD": ["p10", "p11"]},
        "weather_year": 2012,
        "model_year": 2030,
        "case_id": "test",
        "RESOURCE_GROUP_PROFILES": tmp_path,
        "variable_resources": {
            "hydro_conventional": {
                "existing": {
                    "technology": "Conventional Hydroelectric",
                    "profiles": "hydro_conventional.parquet",
                }
            }
        },
        **(settings or {}),
    }
    instance.profile_fallback_fraction = 0.005
    instance.gross_demand = None
    instance.results = results
    if all_gens is not None:
        instance.all_gens = all_gens
    instance.cluster_builder = Mock()
    instance.cluster_builder.find_groups.side_effect = AssertionError(
        "Profile files must not use JSON resource groups"
    )
    return instance


def hydro_results(capacity=100.0, n=2):
    return pd.DataFrame(
        {
            "Resource": [f"SD_conventional_hydroelectric_{i + 1}" for i in range(n)],
            "technology": ["Conventional Hydroelectric"] * n,
            "region": ["SD"] * n,
            "capacity_mw": [capacity] * n,
            "profile": [None] * n,
        }
    )


def hydro_units(rows):
    """rows: (cluster, base region, capacity_mw, operating)."""
    return pd.DataFrame(
        [
            {
                "Resource": f"SD_conventional_hydroelectric_{c}",
                "region": r,
                "model_region": "SD",
                "capacity_mw": cap,
                "operating": op,
            }
            for c, r, cap, op in rows
        ]
    )


class TestAssignExistingProfiles:
    def write(self, tmp_path, frames):
        pd.concat(frames, ignore_index=True).to_parquet(
            tmp_path / "hydro_conventional.parquet"
        )

    def test_profiles_weighted_by_cluster_fleet_capacity(self, tmp_path):
        self.write(tmp_path, [tidy("p10", 0.2, "z134"), tidy("p11", 0.6, "z134")])
        units = hydro_units(
            [
                (1, "p10", 30.0, True),
                (1, "p11", 10.0, True),
                (2, "p11", 50.0, True),
                (2, "p10", 99.0, False),  # Not operating: no weight.
            ]
        )
        instance = make_assigner(tmp_path, hydro_results(), units)
        instance._assign_existing_profiles()
        p1, p2 = instance.results["profile"]
        np.testing.assert_allclose(p1, np.full(HOURS, 0.3))
        np.testing.assert_allclose(p2, np.full(HOURS, 0.6))
        instance.cluster_builder.find_groups.assert_not_called()

    def test_zone_set_setting_selects_profiles(self, tmp_path):
        self.write(
            tmp_path,
            [
                tidy("p10", 0.2, "z134"),
                tidy("p11", 0.2, "z134"),
                tidy("p10", 0.8, "z90"),
                tidy("p11", 0.8, "z90"),
            ],
        )
        units = hydro_units([(1, "p10", 1.0, True), (2, "p11", 1.0, True)])
        instance = make_assigner(tmp_path, hydro_results(), units, {"zone_set": "z90"})
        instance._assign_existing_profiles()
        for p in instance.results["profile"]:
            np.testing.assert_allclose(p, 0.8)

    def test_equal_weights_without_unit_data(self, tmp_path):
        self.write(tmp_path, [tidy("p10", 0.2), tidy("p11", 0.6)])
        instance = make_assigner(tmp_path, hydro_results(n=1))
        instance._assign_existing_profiles()
        np.testing.assert_allclose(instance.results["profile"][0], 0.4)

    def test_utc_offset_rolls_profile(self, tmp_path):
        self.write(tmp_path, [tidy("p10", lambda y, t: float(t))])
        instance = make_assigner(
            tmp_path,
            hydro_results(n=1),
            hydro_units([(1, "p10", 1.0, True)]),
            {"utc_offset": -5},
        )
        instance._assign_existing_profiles()
        assert instance.results["profile"][0][0] == 6.0

    def test_partial_coverage_blends_fallback_within_budget(self, tmp_path, caplog):
        self.write(tmp_path, [tidy("p10", 0.2)])
        units = hydro_units([(1, "p10", 99.0, True), (1, "p11", 1.0, True)])
        instance = make_assigner(tmp_path, hydro_results(n=1), units)
        instance.gross_demand = pd.DataFrame({"SD": np.full(HOURS, 1000.0)})
        instance._assign_existing_profiles()
        np.testing.assert_allclose(
            instance.results["profile"][0], 0.99 * 0.2 + 0.01 * 1.0
        )
        # 1% of 100 MW has no profile; the budget is 0.5% of 1000 MW.
        assert "Affected operating capacity 1 MW" in caplog.text
        assert "p11" in caplog.text

    def test_partial_coverage_over_budget_raises(self, tmp_path):
        self.write(tmp_path, [tidy("p10", 0.2)])
        units = hydro_units([(1, "p10", 50.0, True), (1, "p11", 50.0, True)])
        instance = make_assigner(tmp_path, hydro_results(n=1), units)
        instance.gross_demand = pd.DataFrame({"SD": np.full(HOURS, 1000.0)})
        with pytest.raises(ValueError, match="Affected operating capacity 50 MW"):
            instance._assign_existing_profiles()

    def test_no_profile_for_any_base_region_uses_fallback(self, tmp_path, caplog):
        self.write(tmp_path, [tidy("p99", 0.2)])
        units = hydro_units([(1, "p10", 1.0, True)])
        instance = make_assigner(tmp_path, hydro_results(capacity=1.0, n=1), units)
        instance.gross_demand = pd.DataFrame({"SD": np.full(HOURS, 1000.0)})
        instance._assign_existing_profiles()
        np.testing.assert_array_equal(instance.results["profile"][0], np.ones(HOURS))
        assert "No profile in hydro_conventional.parquet" in caplog.text

    def test_missing_profile_file_raises(self, tmp_path):
        instance = make_assigner(tmp_path, hydro_results(n=1))
        with pytest.raises(FileNotFoundError, match="hydro_conventional.parquet"):
            instance._assign_existing_profiles()

    def test_deprecated_resource_groups_still_load(self, tmp_path, caplog):
        group = ResourceGroup(
            {"technology": "hydro", "small": False, "existing": True},
            metadata=pd.DataFrame(
                {"id": [0, 1], "region": ["p10", "p11"], "capacity_mw": [1.0, 3.0]}
            ),
            profiles=pd.concat(
                [
                    tidy("x", 0.2, years=(2012,)).assign(site_id=0),
                    tidy("x", 0.6, years=(2012,)).assign(site_id=1),
                ]
            ).drop(columns="region"),
        )
        instance = make_assigner(
            tmp_path,
            hydro_results(),
            settings={"variable_resources": {}},
        )
        instance.cluster_builder = Mock()
        instance.cluster_builder.find_groups.return_value = [group]
        with caplog.at_level(logging.WARNING):
            instance._assign_existing_profiles()
        instance.cluster_builder.find_groups.assert_called_with(
            technology="hydro", small=False, existing=True
        )
        # Old path: weighted by the group's metadata capacity.
        for p in instance.results["profile"]:
            np.testing.assert_allclose(p, 0.5)
        assert caplog.text.count("are deprecated") == 1
