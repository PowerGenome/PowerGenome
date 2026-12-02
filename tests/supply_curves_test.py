"""New-build supply curves in the variable resource registry."""

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from powergenome.new_build import add_renewables_clusters
from powergenome.params import build_resource_clusters
from powergenome.resource_clusters import map_technologies
from powergenome.supply_curves import load_supply_curve, prepare_supply_curve
from powergenome.validate import _check_variable_resources
from powergenome.variable_resources import (
    VariableResourceError,
    VariableResourceRegistry,
    get_registry,
)

RG_DIR = Path("tests/test_system/test_data/resource_groups")


def supply_curve_entry(**extra):
    return {
        "technology": "LandbasedWind",
        "supply_curve": "wind_supply_curve.parquet",
        "profiles": "wind_profiles.parquet",
        **extra,
    }


class TestRegistry:
    def test_default_cluster_keys_use_resource_key(self):
        registry = VariableResourceRegistry(
            {"landbasedwind": {"new_build": supply_curve_entry()}}
        )
        assert map_technologies("LandbasedWind", "Class3", registry=registry) == {
            "technology": "landbasedwind"
        }

    def test_detail_entries_with_their_own_files(self):
        registry = VariableResourceRegistry(
            {
                "offshorewind": {
                    "new_build": [
                        {
                            "technology": "OffShoreWind",
                            "detail": ["OTRG1", "OTRG2"],
                            "supply_curve": "fixed_sc.parquet",
                            "profiles": "fixed_p.parquet",
                            "cluster_keys": {
                                "technology": "offshorewind",
                                "turbine_type": "fixed",
                            },
                        },
                        {
                            "technology": "OffShoreWind",
                            "detail": ["OTRG9"],
                            "supply_curve": "floating_sc.parquet",
                            "profiles": "floating_p.parquet",
                            "cluster_keys": {
                                "technology": "offshorewind",
                                "turbine_type": "floating",
                            },
                        },
                    ]
                }
            }
        )
        entry = registry.match_new_build("OffShoreWind", "OTRG9")
        assert entry.supply_curve == "floating_sc.parquet"
        assert entry.cluster_keys["turbine_type"] == "floating"

    def test_cluster_keys_need_technology(self):
        with pytest.raises(VariableResourceError, match="includes 'technology'"):
            VariableResourceRegistry(
                {"w": {"new_build": supply_curve_entry(cluster_keys={"a": 1})}}
            )


def sites(**columns):
    base = {
        "site_id": [1, 2, 3],
        "region": ["a", "a", "b"],
        "capacity_mw": [5.0, 1.0, 2.0],
    }
    base.update(columns)
    return pd.DataFrame(base)


class TestPrepareSupplyCurve:
    def test_zone_sets(self):
        df = pd.concat(
            [sites(zone_set="z134"), sites(zone_set="z90", capacity_mw=[9.0, 9, 9])]
        )
        data, _ = prepare_supply_curve(df, zone_set="z90")
        assert data["capacity_mw"].tolist() == [9.0, 9.0, 9.0]
        with pytest.raises(ValueError, match="Set 'zone_set'"):
            prepare_supply_curve(df)
        with pytest.raises(ValueError, match="zone_set 'z54'"):
            prepare_supply_curve(df, zone_set="z54")
        # The same site id may appear in two zone sets.
        assert len(prepare_supply_curve(df, zone_set="z134")[0]) == 3

    def test_no_site_map_without_profile_id(self):
        data, site_map = prepare_supply_curve(sites())
        assert site_map is None
        assert data["cpa_id"].tolist() == [1, 2, 3]

    @pytest.mark.parametrize(
        "df,message",
        [
            (sites().drop(columns="region"), "missing columns"),
            (sites(site_id=[1, 1, 2]), r"repeats site_id \[1\]"),
            (sites(capacity_mw=[1.0, -1.0, 1.0]), "non-negative"),
            (sites(capacity_mw=[1.0, np.nan, 1.0]), "finite"),
            (sites(region=["a", None, "b"]), "without site_id or region"),
            (sites(profile_id=[1, None, 2]), "without a profile_id"),
        ],
    )
    def test_invalid(self, df, message):
        with pytest.raises(ValueError, match=message):
            prepare_supply_curve(df)


def write_supply_curve_from_test_group(folder: Path) -> None:
    """Convert the test system's onshore wind JSON group to a supply curve."""
    metadata = pd.read_csv(RG_DIR / "onshorewind_lcoe_ReEDS.csv")
    site_map = pd.read_csv(RG_DIR / "site_map_test_data.csv")
    sc = metadata.rename(columns={"CPA_ID": "site_id", "metro_region": "region"})
    sc["profile_id"] = sc["site_id"].map(site_map.set_index("CPA_ID")["Site"])
    sc.to_parquet(folder / "wind_supply_curve.parquet")
    pd.read_csv(RG_DIR / "onshorewind_profiles_test_data_tidy.csv").to_parquet(
        folder / "wind_profiles.parquet"
    )


def new_build_settings(tmp_path, **extra):
    return {
        "renewables_clusters": [
            {
                "region": "p1_2",
                "technology": "landbasedwind",
                "filter": [{"feature": "lcoe", "max": 75}],
                "bin": [{"feature": "lcoe", "weights": "capacity_mw", "q": 2}],
            }
        ],
        "region_aggregations": {"p1_2": ["p1", "p2"]},
        "input_folder": tmp_path,
        "weather_year": 2012,
        "utc_offset": -6,
        **extra,
    }


def new_build_df():
    return pd.DataFrame(
        {
            "technology": ["LandbasedWind_Class3_Moderate", "NaturalGas_CT_Moderate"],
            "region": ["p1_2", "p1_2"],
            "capex_mw": [1000.0, 900.0],
        }
    )


def cluster_summary(result):
    wind = result.loc[result["technology"].str.startswith("LandbasedWind")]
    wind = wind.sort_values("cluster").reset_index(drop=True)
    return wind


def test_supply_curve_matches_json_group(tmp_path):
    """The same sites as a supply curve give the same clusters and profiles."""
    write_supply_curve_from_test_group(tmp_path)
    json_settings = new_build_settings(tmp_path / "json")
    json_result = add_renewables_clusters(
        new_build_df(),
        "p1_2",
        copy.deepcopy(json_settings),
        cluster_builder=build_resource_clusters(str(RG_DIR)),
    )
    sc_settings = new_build_settings(
        tmp_path / "sc",
        RESOURCE_GROUP_PROFILES=tmp_path,
        variable_resources={"landbasedwind": {"new_build": supply_curve_entry()}},
    )
    sc_builder = build_resource_clusters(None)
    sc_result = add_renewables_clusters(
        new_build_df(), "p1_2", copy.deepcopy(sc_settings), cluster_builder=sc_builder
    )
    expected = cluster_summary(json_result)
    actual = cluster_summary(sc_result)
    assert len(actual) == len(expected) > 1
    for col in ["Max_Cap_MW", "lcoe", "interconnect_annuity", "capex_mw"]:
        np.testing.assert_allclose(actual[col], expected[col], err_msg=col)
    for a, e in zip(actual["profile"], expected["profile"]):
        np.testing.assert_allclose(a, e)
    # Other technologies pass through.
    assert "NaturalGas_CT_Moderate" in sc_result["technology"].tolist()


def test_supply_curve_cache_key_includes_zone_set(tmp_path):
    write_supply_curve_from_test_group(tmp_path)
    sc = pd.read_parquet(tmp_path / "wind_supply_curve.parquet")
    pd.concat([sc.assign(zone_set="z1"), sc.assign(zone_set="z2")]).to_parquet(
        tmp_path / "wind_supply_curve.parquet"
    )
    cached = []
    for zone_set in ["z1", "z2"]:
        settings = new_build_settings(
            tmp_path,
            RESOURCE_GROUP_PROFILES=tmp_path,
            zone_set=zone_set,
            variable_resources={"landbasedwind": {"new_build": supply_curve_entry()}},
        )
        add_renewables_clusters(
            new_build_df(),
            "p1_2",
            settings,
            cluster_builder=build_resource_clusters(None),
            cache_results=True,
        )
        folder = tmp_path / "cluster_assignments" / "supply_curves"
        cached.append(set(folder.glob("*_cluster_data.parquet")))
    assert len(cached[0]) == 1
    assert len(cached[1]) == 2


def test_load_supply_curve_checks_profile_columns(tmp_path):
    sites().to_parquet(tmp_path / "wind_supply_curve.parquet")
    pd.DataFrame({"site": [1], "time_index": [1], "value": [0.1]}).to_parquet(
        tmp_path / "wind_profiles.parquet"
    )
    entry = get_registry(
        {"variable_resources": {"landbasedwind": {"new_build": supply_curve_entry()}}}
    ).match_new_build("LandbasedWind")
    with pytest.raises(ValueError, match=r"missing columns \['site_id'\]"):
        load_supply_curve(entry, {"RESOURCE_GROUP_PROFILES": tmp_path})


def test_registry_file_folder_resolves_supply_curve(tmp_path):
    write_supply_curve_from_test_group(tmp_path)
    fragment = tmp_path / "variable_resources.yml"
    fragment.write_text(
        "landbasedwind:\n"
        "  new_build:\n"
        "    technology: LandbasedWind\n"
        "    supply_curve: wind_supply_curve.parquet\n"
        "    profiles: wind_profiles.parquet\n"
    )
    entry = get_registry({"variable_resources": str(fragment)}).match_new_build(
        "LandbasedWind"
    )
    group = load_supply_curve(entry)
    assert group.site_map is not None
    assert (group.metadata.read()["capacity_mw"] > 0).all()


def test_validate_reports_missing_data_files(tmp_path):
    results = _check_variable_resources(
        {
            "RESOURCE_GROUP_PROFILES": tmp_path,
            "variable_resources": {
                "landbasedwind": {"new_build": supply_curve_entry()}
            },
        }
    )
    messages = " ".join(r.message for r in results)
    assert "wind_supply_curve.parquet" in messages
    assert "wind_profiles.parquet" in messages
