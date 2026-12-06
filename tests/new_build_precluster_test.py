"""Tests for the precluster renewables path in add_renewables_clusters."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from powergenome.new_build import add_renewables_clusters
from powergenome.util import calculate_file_hash


@pytest.fixture
def precluster_setup(tmp_path, monkeypatch):
    """Create minimal resource-group files and base new-build DataFrame."""
    monkeypatch.chdir(tmp_path)
    rg_dir = Path("rg")
    rg_dir.mkdir()
    input_dir = Path("in")
    input_dir.mkdir()

    meta_path = rg_dir / "wind_meta.csv"
    prof_path = rg_dir / "wind_profiles.csv"

    pd.DataFrame(
        {
            "id": [0, 1],
            "region": ["A", "A"],
            "capacity_mw": [100.0, 200.0],
            "lcoe": [20.0, 40.0],
        }
    ).to_csv(meta_path, index=False)

    # Tidy profile format with 8760 hours per site
    hours = np.arange(1, 8761)
    pd.concat(
        [
            pd.DataFrame({"site_id": 0, "time_index": hours, "value": 0.3}),
            pd.DataFrame({"site_id": 1, "time_index": hours, "value": 0.6}),
        ],
        ignore_index=True,
    ).to_csv(prof_path, index=False)

    (rg_dir / "landbasedwind.json").write_text(
        json.dumps(
            {
                "technology": "landbasedwind",
                "metadata": "wind_meta.csv",
                "profiles": "wind_profiles.csv",
            }
        )
    )

    df = pd.DataFrame(
        {
            "technology": ["LandbasedWind_Class1_Moderate"],
            "region": ["A"],
            "Inv_Cost_per_MWyr": [1000],
            "Fixed_OM_Cost_per_MWyr": [10],
            "Var_OM_Cost_per_MWh": [0.0],
        }
    )

    return {
        "df": df,
        "rg_dir": rg_dir,
        "input_dir": input_dir,
        "meta_path": meta_path,
        "prof_path": prof_path,
    }


@pytest.mark.parametrize("cache_results", [False, True])
def test_precluster_max_clusters_succeeds(precluster_setup, cache_results):
    """Precluster path with max_clusters works with and without result caching."""
    settings = {
        "RESOURCE_GROUPS": precluster_setup["rg_dir"],
        "input_folder": precluster_setup["input_dir"],
        "renewables_clusters": [
            {
                "region": "A",
                "technology": "landbasedwind",
                "max_clusters": 1,
            }
        ],
    }

    result = add_renewables_clusters(
        precluster_setup["df"],
        region="A",
        settings=settings,
        cache_results=cache_results,
    )

    assert len(result) == 1
    assert result["Max_Cap_MW"].iloc[0] == pytest.approx(300.0)
    assert result["region"].iloc[0] == "A"
    assert result["cluster"].iloc[0] == 1
    assert result["profile"].iloc[0] == pytest.approx(np.full(8760, 0.5))


def test_precluster_cache_uses_real_file_hashes_and_invalidates(precluster_setup):
    """Cache hash includes real metadata/profile SHA256s and invalidates on edits."""
    settings = {
        "RESOURCE_GROUPS": precluster_setup["rg_dir"],
        "input_folder": precluster_setup["input_dir"],
        "renewables_clusters": [
            {
                "region": "A",
                "technology": "landbasedwind",
                "max_clusters": 1,
            }
        ],
    }

    add_renewables_clusters(
        precluster_setup["df"],
        region="A",
        settings=settings,
        cache_results=True,
        use_cache=True,
    )

    hash_maps = list(
        (precluster_setup["input_dir"] / "cluster_assignments").rglob("hash_map.csv")
    )
    assert len(hash_maps) == 1
    hm = pd.read_csv(hash_maps[0])
    assert len(hm) == 1
    assert "no_data" not in hm["name"].iloc[0]
    assert hm["metadata_sha256"].iloc[0] == calculate_file_hash(
        precluster_setup["meta_path"]
    )
    assert hm["profiles_sha256"].iloc[0] == calculate_file_hash(
        precluster_setup["prof_path"]
    )

    # Update metadata capacity; cache key must change and recompute Max_Cap_MW.
    pd.DataFrame(
        {
            "id": [0, 1],
            "region": ["A", "A"],
            "capacity_mw": [150.0, 250.0],
            "lcoe": [20.0, 40.0],
        }
    ).to_csv(precluster_setup["meta_path"], index=False)

    updated = add_renewables_clusters(
        precluster_setup["df"],
        region="A",
        settings=settings,
        cache_results=True,
        use_cache=True,
    )
    assert updated["Max_Cap_MW"].iloc[0] == pytest.approx(400.0)


def test_precluster_max_lcoe_and_cap_multiplier(precluster_setup):
    """Precluster keys max_lcoe and cap_multiplier work through add_renewables_clusters."""
    settings = {
        "RESOURCE_GROUPS": precluster_setup["rg_dir"],
        "input_folder": precluster_setup["input_dir"],
        "precluster_renewables": True,
        "renewables_clusters": [
            {
                "region": "A",
                "technology": "landbasedwind",
                "max_lcoe": 25.0,
                "cap_multiplier": 0.5,
            }
        ],
    }

    result = add_renewables_clusters(
        precluster_setup["df"],
        region="A",
        settings=settings,
        cache_results=True,
    )

    assert len(result) == 1
    assert result["Max_Cap_MW"].iloc[0] == pytest.approx(50.0)


def test_precluster_flag_only_without_max_keys(precluster_setup):
    """Setting precluster_renewables=True alone triggers the precluster path."""
    settings = {
        "RESOURCE_GROUPS": precluster_setup["rg_dir"],
        "input_folder": precluster_setup["input_dir"],
        "precluster_renewables": True,
        "renewables_clusters": [
            {
                "region": "A",
                "technology": "landbasedwind",
            }
        ],
    }

    result = add_renewables_clusters(
        precluster_setup["df"],
        region="A",
        settings=settings,
        cache_results=False,
    )

    assert len(result) == 2
    assert result["Max_Cap_MW"].sum() == pytest.approx(300.0)


@pytest.mark.parametrize("cache_results", [False, True])
@pytest.mark.parametrize(
    "cluster_def",
    [
        {"region": "A", "technology": "landbasedwind", "turbine_type": "missing"},
        {
            "region": "A",
            "technology": "landbasedwind",
            "turbine_type": "missing",
            "max_clusters": 1,
        },
    ],
)
def test_no_matching_resource_group_raises_value_error(
    precluster_setup, cache_results, cluster_def
):
    """No-match resource groups raise ValueError even when cache_results is True."""
    settings = {
        "RESOURCE_GROUPS": precluster_setup["rg_dir"],
        "input_folder": precluster_setup["input_dir"],
        "renewables_clusters": [cluster_def],
    }

    with pytest.raises(ValueError, match="Parameters do not match any resource groups"):
        add_renewables_clusters(
            precluster_setup["df"],
            region="A",
            settings=settings,
            cache_results=cache_results,
        )
