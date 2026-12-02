"""Tests for the variable resource registry."""

import re

import numpy as np
import pandas as pd
import pytest

from powergenome.resource_clusters import map_eia_technology, map_technologies
from powergenome.variable_resources import (
    VariableResourceError,
    VariableResourceRegistry,
    default_resources,
    get_registry,
    merge_resources,
    split_new_build_name,
)

# Frozen copies of the hard-coded maps the registry replaced. The registry
# defaults must resolve every key to the same resource group.
OLD_NREL_ATB_TECHNOLOGY_MAP = {
    ("utilitypv", None): {"technology": "utilitypv"},
    ("landbasedwind", None): {"technology": "landbasedwind"},
    ("offshorewind", None): {"technology": "offshorewind"},
    ("geothermal", "hydrobinary"): {
        "technology": "geothermal",
        "type": "geohydrobinary",
    },
    ("geothermal", "hydroflash"): {"technology": "geothermal", "type": "geohydroflash"},
    ("geothermal", "nfegsflash"): {"technology": "geothermal", "type": "egs"},
    ("hydropower", None): {"technology": "hydro"},
    **{
        ("offshorewind", f"otrg{x}"): {
            "technology": "offshorewind",
            "turbine_type": "fixed",
        }
        for x in range(1, 8)
    },
    **{
        ("offshorewind", f"class{x}"): {
            "technology": "offshorewind",
            "turbine_type": "fixed",
        }
        for x in range(1, 8)
    },
    **{
        ("offshorewind", f"otrg{x}"): {
            "technology": "offshorewind",
            "turbine_type": "floating",
        }
        for x in range(8, 16)
    },
    **{
        ("offshorewind", f"class{x}"): {
            "technology": "offshorewind",
            "turbine_type": "floating",
        }
        for x in range(8, 16)
    },
}
OLD_EIA_TECHNOLOGY_MAP = {
    "conventionalhydroelectric": {"technology": "hydro", "small": False},
    "runofriverhydroelectric": {"technology": "hydro", "small": True},
    "onshorewindturbine": {"technology": "landbasedwind"},
    "offshorewindturbine": {"technology": "offshorewind"},
    "solarphotovoltaic": {"technology": "utilitypv"},
    # The old literal listed "hydnd" twice; Python kept the second value.
    "hydnd": {"technology": "hydro", "type": "hydnd"},
    "hydd": {"technology": "hydro", "type": "hydd"},
    "hyded": {"technology": "hydro", "type": "hyded"},
    "hydend": {"technology": "hydro", "type": "hydend"},
    "hydnpd": {"technology": "hydro", "type": "hydnpd"},
    "hydnpnd": {"technology": "hydro", "type": "hydnpnd"},
    "hydsd": {"technology": "hydro", "type": "hydsd"},
    "hydsnd": {"technology": "hydro", "type": "hydsnd"},
    "hydud": {"technology": "hydro", "type": "hydud"},
    "hydund": {"technology": "hydro", "type": "hydund"},
    "wind-ons": {"technology": "landbasedwind"},
    "upv": {"technology": "utilitypv"},
    "pvb": {"technology": "utilitypv"},
}


def _normalize(x):
    if not x:
        return x
    return re.sub(r"\s+|_", "", x.lower())


def old_map_technologies(tech, detail=None):
    """The matching rule the registry replaced."""
    tech = _normalize(tech)
    detail = _normalize(detail)
    group = {}
    for k, v in OLD_NREL_ATB_TECHNOLOGY_MAP.items():
        if (tech == k[0] or not k[0]) and (detail == k[1] or not k[1]):
            group.update(v)
    return group


NEW_BUILD_PROBES = sorted(
    set(OLD_NREL_ATB_TECHNOLOGY_MAP)
    | {(tech, None) for tech, _ in OLD_NREL_ATB_TECHNOLOGY_MAP}
    | {(tech, "unknowndetail") for tech, _ in OLD_NREL_ATB_TECHNOLOGY_MAP}
    | {("unknown", None), ("UtilityPV", "LosAngeles"), ("Off Shore_Wind", "OTRG 12")},
    key=str,
)


@pytest.mark.parametrize("tech,detail", NEW_BUILD_PROBES)
def test_default_new_build_matches_old_map(tech, detail):
    assert map_technologies(tech, detail) == old_map_technologies(tech, detail)


@pytest.mark.parametrize("tech", sorted(OLD_EIA_TECHNOLOGY_MAP))
def test_default_existing_matches_old_map(tech):
    assert map_eia_technology(tech) == OLD_EIA_TECHNOLOGY_MAP[tech]


@pytest.mark.parametrize(
    "tech", ["Small Hydroelectric", "Natural Gas Fired Combined Cycle", "", None]
)
def test_unlisted_existing_technology_has_no_group(tech):
    assert map_eia_technology(tech) == {}


def test_returned_group_is_a_copy():
    group = map_eia_technology("Solar Photovoltaic")
    group["existing"] = True
    assert map_eia_technology("Solar Photovoltaic") == {"technology": "utilitypv"}


@pytest.mark.parametrize(
    "name,expected",
    [
        ("UtilityPV_Class1_Moderate", ("UtilityPV", "Class1", "Moderate")),
        ("NaturalGas__Moderate", ("NaturalGas", "", "Moderate")),
        ("UtilityPV_Class1_Moderate_extra", ("UtilityPV", "Class1", "Moderate")),
        ("UtilityPV", ("UtilityPV", None, None)),
    ],
)
def test_split_new_build_name(name, expected):
    assert split_new_build_name(name) == expected


def geothermal_existing():
    return {
        "existing": {
            "technology": "Geothermal",
            "resource_group": {"technology": "geothermal"},
        }
    }


class TestSettingsMerge:
    def test_settings_add_resource(self):
        registry = get_registry({"variable_resources": {"geo": geothermal_existing()}})
        assert map_eia_technology("Geothermal", registry=registry) == {
            "technology": "geothermal"
        }
        # Defaults are kept.
        assert map_eia_technology("Solar Photovoltaic", registry=registry) == {
            "technology": "utilitypv"
        }
        # The packaged registry is unchanged.
        assert map_eia_technology("Geothermal") == {}

    def test_settings_replace_resource_whole(self):
        registry = get_registry(
            {
                "variable_resources": {
                    "utilitypv": {
                        "existing": {
                            "technology": "Solar Photovoltaic",
                            "resource_group": {"technology": "solar"},
                        }
                    }
                }
            }
        )
        assert map_eia_technology("Solar Photovoltaic", registry=registry) == {
            "technology": "solar"
        }
        assert map_eia_technology("upv", registry=registry) == {}
        assert map_technologies("UtilityPV", registry=registry) == {}

    def test_settings_remove_resource(self):
        registry = get_registry({"variable_resources": {"hydro_reeds": None}})
        assert map_eia_technology("hydd", registry=registry) == {}
        assert "hydro_reeds" in default_resources()

    def test_settings_must_be_mapping(self):
        with pytest.raises(VariableResourceError, match="must be a mapping"):
            get_registry({"variable_resources": [5]})
        with pytest.raises(VariableResourceError, match="does not exist"):
            get_registry({"variable_resources": "no_such_registry.yml"})

    def test_merge_does_not_mutate_inputs(self):
        defaults = {"a": {"x": 1}}
        merged = merge_resources(defaults, {"b": {"y": 2}})
        merged["a"]["x"] = 5
        assert defaults == {"a": {"x": 1}}


def entry(tech, detail=None, group=None):
    e = {"technology": tech, "resource_group": group or {"technology": "x"}}
    if detail is not None:
        e["detail"] = detail
    return e


class TestMatching:
    def test_detail_beats_no_detail_regardless_of_order(self):
        registry = VariableResourceRegistry(
            {
                "b": {"new_build": entry("Wind", "Fixed", {"technology": "fixed"})},
                "a": {"new_build": entry("Wind", group={"technology": "any"})},
            }
        )
        assert registry.match_new_build("wind", "fixed").resource == "b"
        assert registry.match_new_build("wind", "other").resource == "a"
        assert registry.match_new_build("wind").resource == "a"

    def test_detail_only_entries_need_a_detail(self):
        registry = VariableResourceRegistry({"geo": {"new_build": entry("Geo", "A")}})
        assert registry.match_new_build("Geo") is None
        assert registry.match_new_build("Geo", "B") is None
        assert registry.match_new_build("geo", "a").resource == "geo"

    def test_technology_list_and_normalization(self):
        registry = VariableResourceRegistry(
            {
                "hydro": {
                    "existing": entry(["Conventional Hydroelectric", "hyd_d"]),
                    "new_build": entry(["Hydropower", "Water Power"]),
                }
            }
        )
        assert registry.match_existing("HYDD").resource == "hydro"
        assert registry.match_existing("conventional_hydroelectric").resource == (
            "hydro"
        )
        assert registry.match_new_build("water_power").resource == "hydro"

    def test_numeric_names(self):
        registry = VariableResourceRegistry({"r": {"new_build": entry("Tech", [1, 2])}})
        assert registry.match_new_build("tech", "2").resource == "r"


class TestLoadErrors:
    def test_existing_name_claimed_by_two_resources(self):
        with pytest.raises(VariableResourceError, match="resources 'a' and 'b'"):
            VariableResourceRegistry(
                {
                    "a": {"existing": entry("Geothermal")},
                    "b": {"existing": entry("geo_thermal")},
                }
            )

    def test_existing_name_repeated_in_one_side(self):
        with pytest.raises(VariableResourceError, match="repeats"):
            VariableResourceRegistry({"a": {"existing": entry(["hydd", "HYDD"])}})
        with pytest.raises(VariableResourceError, match="twice in resource 'a'"):
            VariableResourceRegistry(
                {"a": {"existing": [entry("hydd"), entry("hydd")]}}
            )

    def test_new_build_detail_repeated(self):
        with pytest.raises(VariableResourceError, match="repeats"):
            VariableResourceRegistry({"a": {"new_build": entry("W", ["A", "a"])}})

    def test_new_build_tie_without_detail(self):
        with pytest.raises(VariableResourceError, match="with no detail"):
            VariableResourceRegistry(
                {"a": {"new_build": entry("Wind")}, "b": {"new_build": entry("wind")}}
            )

    def test_new_build_tie_on_shared_detail(self):
        with pytest.raises(VariableResourceError, match=r"detail \['b'\]"):
            VariableResourceRegistry(
                {
                    "a": {
                        "new_build": [entry("Wind", ["A", "B"]), entry("Wind", "b")],
                    }
                }
            )

    def test_new_build_detail_sets_that_do_not_overlap_are_fine(self):
        registry = VariableResourceRegistry(
            {"a": {"new_build": [entry("Wind", "A"), entry("Wind", "B")]}}
        )
        assert len(registry.new_build) == 2

    @pytest.mark.parametrize(
        "definition,message",
        [
            ({}, "needs an 'existing' or 'new_build' side"),
            ("utilitypv", "must be a mapping"),
            ({"existing": entry("x"), "profiles": "f"}, "unknown keys"),
            ({"existing": {"technology": "x"}}, "exactly one of"),
            (
                {"existing": dict(entry("x"), profiles="p.parquet")},
                "exactly one of",
            ),
            ({"existing": {"technology": "x", "profiles": 3}}, "must be a file"),
            ({"new_build": {"technology": "x"}}, "needs 'supply_curve' and 'profiles'"),
            (
                {"new_build": {"technology": "x", "supply_curve": "s.parquet"}},
                "needs 'supply_curve' and 'profiles'",
            ),
            (
                {"new_build": dict(entry("x"), supply_curve="s", profiles="p")},
                "use either 'resource_group'",
            ),
            (
                {"new_build": dict(entry("x"), cluster_keys={"a": 1})},
                "use either 'resource_group'",
            ),
            ({"existing": {"resource_group": {"t": 1}}}, "missing 'technology'"),
            ({"existing": dict(entry("x"), detail="d")}, "unknown keys"),
            ({"existing": entry([])}, "is empty"),
            ({"existing": entry("x", group={"existing": True})}, "cannot set"),
            ({"new_build": ["UtilityPV"]}, "must be mappings"),
            ({"new_build": entry({"a": 1})}, "must be a name or a list"),
        ],
    )
    def test_malformed_definitions(self, definition, message):
        with pytest.raises(VariableResourceError, match=message):
            VariableResourceRegistry({"r": definition})

    def test_errors_are_value_errors(self):
        assert issubclass(VariableResourceError, ValueError)


def test_existing_profiles_use_settings_registry():
    """A settings-only resource gets an existing profile with no code change."""
    from unittest.mock import Mock

    from powergenome.generators import GeneratorClusters
    from powergenome.resource_clusters import ResourceGroup

    cls = GeneratorClusters.__wrapped__
    instance = cls.__new__(cls)
    instance.settings = {
        "region_aggregations": {},
        "weather_year": 2013,
        "variable_resources": {"geo": geothermal_existing()},
    }
    instance.profile_fallback_fraction = 0.005
    instance.gross_demand = None
    instance.results = pd.DataFrame(
        {
            "Resource": ["p1_geothermal_1"],
            "technology": ["Geothermal"],
            "region": ["p1"],
            "capacity_mw": [10.0],
            "profile": [None],
        }
    )
    profiles = pd.DataFrame(
        {
            "site_id": [0] * 24,
            "time_index": range(1, 25),
            "weather_year": 2013,
            "value": 0.9,
        }
    )
    group = ResourceGroup(
        {"technology": "geothermal", "existing": True},
        metadata=pd.DataFrame({"id": [0], "region": ["p1"], "capacity_mw": [10.0]}),
        profiles=profiles,
    )
    instance.cluster_builder = Mock()
    instance.cluster_builder.find_groups.return_value = [group]
    instance._assign_existing_profiles()
    instance.cluster_builder.find_groups.assert_called_once_with(
        technology="geothermal", existing=True
    )
    np.testing.assert_allclose(instance.results.profile.iloc[0], np.full(24, 0.9))


def test_validate_settings_reports_registry_errors():
    from powergenome.validate import _check_variable_resources

    assert _check_variable_resources({}) == []
    results = _check_variable_resources(
        {"variable_resources": {"geo": {"existing": entry("Solar Photovoltaic")}}}
    )
    assert len(results) == 1
    assert results[0].category == "variable_resources"
    assert "'utilitypv' and 'geo'" in results[0].message
