"""Tests for the precluster (max_clusters / max_lcoe) path of add_renewables_clusters."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from powergenome.new_build import add_renewables_clusters
from powergenome.resource_clusters import ClusterBuilder, ResourceGroup


def _builder(tmp_path):
    metadata_path = tmp_path / "metadata.csv"
    profiles_path = tmp_path / "profiles.csv"
    metadata = pd.DataFrame(
        {"id": [0, 1], "region": ["A", "A"], "capacity_mw": [1.0, 2.0], "lcoe": [1, 2]}
    )
    profiles = pd.DataFrame({"0": np.full(8784, 0.1), "1": np.full(8784, 0.4)})
    metadata.to_csv(metadata_path, index=False)
    profiles.to_csv(profiles_path, index=False)
    group = {
        "technology": "landbasedwind",
        "existing": False,
        "metadata": str(metadata_path),
        "profiles": str(profiles_path),
    }
    return ClusterBuilder([ResourceGroup(group, metadata, profiles)])


def _settings(tmp_path, cluster_def):
    return {
        "input_folder": tmp_path,
        "RESOURCE_GROUPS": "rg",
        "renewables_clusters": [cluster_def],
    }


def _df():
    return pd.DataFrame(
        {
            "technology": ["landbasedwind_class1_moderate"],
            "region": ["A"],
            "Fixed_OM_Cost_per_MWyr": [1.0],
        }
    )


@pytest.mark.parametrize("cache_results", [False, True])
def test_precluster_max_clusters(tmp_path, cache_results):
    settings = _settings(
        tmp_path, {"region": "A", "technology": "landbasedwind", "max_clusters": 1}
    )
    out = add_renewables_clusters(
        _df(),
        "A",
        settings,
        cluster_builder=_builder(tmp_path),
        cache_results=cache_results,
    )
    assert len(out) == 1
    assert out["Max_Cap_MW"].iloc[0] == 3
    cached = list((tmp_path / "cluster_assignments").rglob("*_cluster_data.parquet"))
    assert bool(cached) is cache_results


def test_precluster_cache_key_uses_file_hashes(tmp_path):
    settings = _settings(
        tmp_path, {"region": "A", "technology": "landbasedwind", "max_clusters": 1}
    )
    add_renewables_clusters(
        _df(), "A", settings, cluster_builder=_builder(tmp_path), cache_results=True
    )
    hash_map = pd.read_csv(next((tmp_path / "cluster_assignments").rglob("hash_map.csv")))
    assert "no_data" not in hash_map["name"].iloc[0]
    assert hash_map["metadata_path"].iloc[0] != "None"


@pytest.mark.parametrize("cache_results", [False, True])
def test_precluster_no_matching_group_raises_clear_error(tmp_path, cache_results):
    settings = _settings(
        tmp_path,
        {
            "region": "A",
            "technology": "landbasedwind",
            "max_clusters": 1,
            "turbine_type": "nonexistent",
        },
    )
    with pytest.raises(ValueError, match="do not match any resource groups"):
        add_renewables_clusters(
            _df(),
            "A",
            settings,
            cluster_builder=_builder(tmp_path),
            cache_results=cache_results,
        )
