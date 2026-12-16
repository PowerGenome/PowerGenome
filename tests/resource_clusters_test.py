"""Tests for resource_clusters.py — ResourceGroup._read_profiles and test_profiles."""

import json
import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from powergenome.params import build_resource_clusters
from powergenome.resource_clusters import ResourceGroup, Table, ZoneSetTable


@pytest.fixture
def tidy_profiles_df():
    """Tidy-format profiles: 3 sites × 24 hours."""
    np.random.seed(42)
    n_hours = 24
    site_ids = [0, 1, 2]
    records = []
    for sid in site_ids:
        for t in range(1, n_hours + 1):
            records.append(
                {"site_id": sid, "time_index": t, "value": np.random.random()}
            )
    return pd.DataFrame(records)


@pytest.fixture
def tidy_profiles_with_weather_df():
    """Tidy-format profiles with weather_year: 3 sites × 24 hours × 2 years."""
    np.random.seed(42)
    n_hours = 24
    site_ids = [0, 1, 2]
    weather_years = [2012, 2013]
    records = []
    for sid in site_ids:
        for wy in weather_years:
            for t in range(1, n_hours + 1):
                records.append(
                    {
                        "site_id": sid,
                        "time_index": t,
                        "value": np.random.random(),
                        "weather_year": wy,
                    }
                )
    return pd.DataFrame(records)


@pytest.fixture
def tidy_profiles_valid_df():
    """Tidy-format profiles with valid 8760 hours."""
    np.random.seed(42)
    n_hours = 8760
    site_ids = [0, 1]
    records = []
    for sid in site_ids:
        for t in range(1, n_hours + 1):
            records.append(
                {"site_id": sid, "time_index": t, "value": np.random.random()}
            )
    return pd.DataFrame(records)


@pytest.fixture
def wide_profiles_valid_df():
    """Wide-format profiles with valid 8760 hours."""
    np.random.seed(42)
    n_hours = 8760
    return pd.DataFrame(
        {"0": np.random.random(n_hours), "1": np.random.random(n_hours)}
    )


@pytest.fixture
def wide_profiles_df():
    """Wide-format profiles: 3 sites as columns × 24 rows."""
    np.random.seed(42)
    n_hours = 24
    return pd.DataFrame(
        {
            "0": np.random.random(n_hours),
            "1": np.random.random(n_hours),
            "2": np.random.random(n_hours),
        }
    )


@pytest.fixture
def unrecognized_profiles_df():
    """Neither tidy nor wide — completely unrelated columns."""
    np.random.seed(42)
    return pd.DataFrame({"foo": range(10), "bar": np.random.random(10)})


@pytest.fixture
def metadata_df():
    """Minimal metadata for 3 sites."""
    return pd.DataFrame(
        {"id": [0, 1, 2], "region": ["A", "A", "B"], "capacity_mw": [100, 200, 150]}
    )


@pytest.fixture
def metadata_df_2():
    """Minimal metadata for 2 sites (for valid-length tests)."""
    return pd.DataFrame({"id": [0, 1], "region": ["A", "A"], "capacity_mw": [100, 200]})


@pytest.fixture
def resource_group_tidy(metadata_df, tidy_profiles_df):
    """ResourceGroup with tidy-format profiles in memory."""
    group = {"technology": "utilitypv"}
    return ResourceGroup(group, metadata=metadata_df, profiles=tidy_profiles_df)


@pytest.fixture
def resource_group_tidy_weather(metadata_df, tidy_profiles_with_weather_df):
    """ResourceGroup with tidy + weather_year profiles in memory."""
    group = {"technology": "utilitypv"}
    return ResourceGroup(
        group, metadata=metadata_df, profiles=tidy_profiles_with_weather_df
    )


@pytest.fixture
def resource_group_wide(metadata_df, wide_profiles_df):
    """ResourceGroup with wide-format profiles in memory."""
    group = {"technology": "utilitypv"}
    return ResourceGroup(group, metadata=metadata_df, profiles=wide_profiles_df)


@pytest.fixture
def resource_group_unrecognized(metadata_df, unrecognized_profiles_df):
    """ResourceGroup with unrecognized-format profiles in memory."""
    group = {"technology": "utilitypv"}
    return ResourceGroup(group, metadata=metadata_df, profiles=unrecognized_profiles_df)


# ── _read_profiles tests ──────────────────────────────────────────────


class TestReadProfiles:
    """Test ResourceGroup._read_profiles in all format/weather_year combinations."""

    def test_tidy_no_weather_year(self, resource_group_tidy):
        """Tidy format without weather_year: returns wide DataFrame of requested sites."""
        result = resource_group_tidy._read_profiles(site_ids=[0, 1])
        assert isinstance(result, pd.DataFrame)
        assert list(result.columns) == [0, 1]
        assert len(result) == 24  # n_hours

    def test_tidy_with_weather_year_single(self, resource_group_tidy_weather):
        """Tidy format with weather_year filter: returns only the specified year."""
        result = resource_group_tidy_weather._read_profiles(
            site_ids=[0, 1], weather_year=2012
        )
        assert isinstance(result, pd.DataFrame)
        assert list(result.columns) == [0, 1]
        assert len(result) == 24  # only 2012

    def test_tidy_with_weather_year_list(self, resource_group_tidy_weather):
        """Tidy format with weather_year list: concatenates years."""
        result = resource_group_tidy_weather._read_profiles(
            site_ids=[0, 1], weather_year=[2012, 2013]
        )
        assert isinstance(result, pd.DataFrame)
        assert list(result.columns) == [0, 1]
        assert len(result) == 48  # 2 years × 24h each

    def test_tidy_with_weather_year_missing(self, resource_group_tidy_weather):
        """Tidy format: weather_year not in data raises ValueError."""
        with pytest.raises(ValueError, match="None of the requested weather years"):
            resource_group_tidy_weather._read_profiles(site_ids=[0], weather_year=9999)

    def test_tidy_with_weather_year_all_missing(self, resource_group_tidy_weather):
        """Tidy format: requesting nonexistent weather years raises ValueError."""
        with pytest.raises(ValueError, match="None of the requested weather years"):
            resource_group_tidy_weather._read_profiles(
                site_ids=[0], weather_year=[9999, 8888]
            )

    def test_tidy_missing_site_ids_filled(self, resource_group_tidy):
        """Tidy format: missing site IDs are filled with 1.0."""
        result = resource_group_tidy._read_profiles(site_ids=[0, 99])
        assert list(result.columns) == [0, 99]
        assert (result[99] == 1.0).all()

    def test_wide_no_weather_year(self, resource_group_wide, caplog):
        """Wide format without weather_year: warns and loads requested columns."""
        with caplog.at_level(logging.WARNING):
            result = resource_group_wide._read_profiles(site_ids=[0, 1])
        assert "wide format" in caplog.text.lower()
        assert list(result.columns) == [0, 1]
        assert len(result) == 24

    def test_wide_missing_site_ids_filled(self, resource_group_wide, caplog):
        """Wide format: missing site IDs filled with 1.0."""
        with caplog.at_level(logging.WARNING):
            result = resource_group_wide._read_profiles(site_ids=[0, 99])
        assert list(result.columns) == [0, 99]
        assert (result[99] == 1.0).all()

    def test_wide_with_weather_year_raises(self, resource_group_wide):
        """Wide format with weather_year specified: raises ValueError."""
        with pytest.raises(ValueError, match="weather_year filtering requires tidy"):
            resource_group_wide._read_profiles(site_ids=[0], weather_year=2012)

    def test_unrecognized_format_raises(self, resource_group_unrecognized):
        """Neither tidy nor wide (no matching columns): raises ValueError."""
        with pytest.raises(
            ValueError, match="Profiles file has an unrecognized format"
        ):
            resource_group_unrecognized._read_profiles(site_ids=[0, 1])

    def test_unrecognized_format_with_weather_year_raises(
        self, resource_group_unrecognized
    ):
        """Unrecognized format with weather_year: raises ValueError."""
        with pytest.raises(
            ValueError, match="Profiles file has an unrecognized format"
        ):
            resource_group_unrecognized._read_profiles(site_ids=[0], weather_year=2012)

    def test_wide_generates_deprecation_warning(self, resource_group_wide, caplog):
        """Wide format should log a deprecation warning via logger."""
        with caplog.at_level(logging.WARNING):
            resource_group_wide._read_profiles(site_ids=[0])
        assert "wide format" in caplog.text.lower()

    def test_tidy_multiyear_no_weather_year_concatenates(
        self, resource_group_tidy_weather, caplog
    ):
        """Tidy multiyear without explicit weather_year: concatenates all years."""
        # Target the module logger explicitly: settings_test imports set the
        # parent "powergenome" logger to INFO, which would otherwise suppress
        # the DEBUG record regardless of the root logger level.
        with caplog.at_level(logging.DEBUG, logger="powergenome.resource_clusters"):
            result = resource_group_tidy_weather._read_profiles(site_ids=[0])
        assert "concatenating all available years" in caplog.text
        assert len(result) == 48  # 2 years × 24h


# ── test_profiles tests ───────────────────────────────────────────────


class TestTestProfiles:
    """Test ResourceGroup.test_profiles validation."""

    def test_tidy_valid_passes(self, metadata_df_2, tidy_profiles_valid_df):
        """Tidy format with valid length (8760h): no error."""
        group = {"technology": "utilitypv"}
        rg = ResourceGroup(
            group, metadata=metadata_df_2, profiles=tidy_profiles_valid_df
        )
        rg.test_profiles()  # should not raise

    def test_wide_valid_passes(self, metadata_df_2, wide_profiles_valid_df):
        """Wide format with site IDs matching metadata IDs and 8760h: no error."""
        group = {"technology": "utilitypv"}
        rg = ResourceGroup(
            group, metadata=metadata_df_2, profiles=wide_profiles_valid_df
        )
        rg.test_profiles()  # should not raise

    def test_unrecognized_format_raises(self, resource_group_unrecognized):
        """Neither tidy nor wide: raises ValueError."""
        with pytest.raises(
            ValueError, match="Profiles file has an unrecognized format"
        ):
            resource_group_unrecognized.test_profiles()

    def test_no_profiles_returns_none(self, metadata_df):
        """No profiles: test_profiles returns None."""
        group = {"technology": "utilitypv"}
        rg = ResourceGroup(group, metadata=metadata_df)
        assert rg.test_profiles() is None

    def test_tidy_bad_length_raises(self, metadata_df):
        """Tidy format with invalid hour count: raises ValueError."""
        bad_profiles = pd.DataFrame(
            {
                "site_id": [0] * 100,
                "time_index": range(1, 101),
                "value": np.random.random(100),
            }
        )
        group = {"technology": "utilitypv"}
        rg = ResourceGroup(group, metadata=metadata_df, profiles=bad_profiles)
        with pytest.raises(ValueError, match="not a multiple of 8760 or 8784"):
            rg.test_profiles()

    def test_wide_bad_length_raises(self, metadata_df):
        """Wide format with invalid hour count: raises ValueError."""
        bad_wide = pd.DataFrame(
            {"0": np.random.random(100), "1": np.random.random(100)}
        )
        group = {"technology": "utilitypv"}
        rg = ResourceGroup(group, metadata=metadata_df, profiles=bad_wide)
        with pytest.raises(ValueError, match="not a multiple of 8760 or 8784"):
            rg.test_profiles()


# ── get_clusters UTC-offset shifting ──────────────────────────────────


def _two_site_group(site_values):
    """ResourceGroup with sites 0 (1 MW) and 1 (2 MW) and 8760-hour profiles."""
    metadata = pd.DataFrame(
        {"id": [0, 1], "region": ["A", "A"], "capacity_mw": [1.0, 2.0]}
    )
    profiles = pd.concat(
        [
            pd.DataFrame(
                {"site_id": sid, "time_index": range(1, 8761), "value": values}
            )
            for sid, values in site_values.items()
        ],
        ignore_index=True,
    )
    return ResourceGroup(
        {"technology": "utilitypv"}, metadata=metadata, profiles=profiles
    )


class TestGetClustersUtcOffset:
    """The UTC offset must roll each site's profile within that site only."""

    @pytest.mark.parametrize("utc_offset", [0, 1, -5])
    def test_constant_sites_stay_constant_unclustered(self, utc_offset):
        rg = _two_site_group({0: np.full(8760, 1.0), 1: np.full(8760, 2.0)})

        clusters = rg.get_clusters(max_clusters=2, utc_offset=utc_offset)

        profiles = {idx[0]: row["profile"] for idx, row in clusters.iterrows()}
        np.testing.assert_array_equal(profiles[0], np.full(8760, 1.0))
        np.testing.assert_array_equal(profiles[1], np.full(8760, 2.0))

    @pytest.mark.parametrize("utc_offset", [0, 1, -5])
    def test_constant_sites_stay_constant_weighted(self, utc_offset):
        rg = _two_site_group({0: np.full(8760, 1.0), 1: np.full(8760, 2.0)})

        clusters = rg.get_clusters(max_clusters=1, utc_offset=utc_offset)

        assert len(clusters) == 1
        # Capacity-weighted mean of 1.0 (1 MW) and 2.0 (2 MW).
        np.testing.assert_allclose(
            clusters["profile"].iloc[0], np.full(8760, 5.0 / 3.0)
        )

    @pytest.mark.parametrize("utc_offset", [1, -5])
    def test_each_site_rolls_within_itself(self, utc_offset):
        site_values = {0: np.arange(8760.0), 1: np.arange(8760.0) + 10000.0}
        rg = _two_site_group(site_values)

        clusters = rg.get_clusters(max_clusters=2, utc_offset=utc_offset)

        for idx, row in clusters.iterrows():
            site = idx[0]
            np.testing.assert_array_equal(
                row["profile"], np.roll(site_values[site], utc_offset)
            )


# ── Profile path resolution (single path or list) ─────────────────────


def _write_group(tmp_path, technology, metadata, profiles):
    """Write a minimal resource group alongside its metadata file."""
    (tmp_path / "meta.csv").write_text("id,region,capacity_mw\n1,A,10\n")
    group = {
        "technology": technology,
        "metadata": metadata,
        "profiles": profiles,
    }
    return group


class TestProfilePathList:
    """Profile files may live in any of several listed profile folders."""

    def test_profile_resolved_from_first_matching_root(self, tmp_path):
        root_a = tmp_path / "profiles_a"
        root_a.mkdir()
        root_b = tmp_path / "profiles_b"
        root_b.mkdir()
        (root_a / "pv_profiles.csv").write_text("0\n0.5\n")

        group = _write_group(tmp_path, "utilitypv", "meta.csv", "pv_profiles.csv")
        rg = ResourceGroup(group, path=str(tmp_path), profile_path=[root_a, root_b])

        assert rg.group["profiles"] == root_a / "pv_profiles.csv"

    def test_profile_searched_in_later_listed_root(self, tmp_path):
        root_a = tmp_path / "profiles_a"
        root_a.mkdir()
        root_b = tmp_path / "profiles_b"
        root_b.mkdir()
        (root_b / "wind_profiles.csv").write_text("0\n0.5\n")

        group = _write_group(tmp_path, "landbasedwind", "meta.csv", "wind_profiles.csv")
        rg = ResourceGroup(group, path=str(tmp_path), profile_path=[root_a, root_b])

        assert rg.group["profiles"] == root_b / "wind_profiles.csv"

    def test_falls_back_to_group_folder_when_no_root_matches(self, tmp_path):
        root = tmp_path / "profiles"
        root.mkdir()
        (tmp_path / "profiles.csv").write_text("0\n0.5\n")

        group = _write_group(tmp_path, "utilitypv", "meta.csv", "profiles.csv")
        rg = ResourceGroup(group, path=str(tmp_path), profile_path=[root])

        assert rg.group["profiles"] == tmp_path / "profiles.csv"

    def test_settins_list_profile_roots_are_checked(self, tmp_path, monkeypatch):
        import powergenome.params as params

        root = tmp_path / "profiles"
        root.mkdir()
        (root / "solar_profiles.csv").write_text("0\n0.5\n")
        monkeypatch.setitem(
            params.SETTINGS,
            "RESOURCE_GROUP_PROFILES",
            [tmp_path / "missing", root],
        )

        group = _write_group(tmp_path, "utilitypv", "meta.csv", "solar_profiles.csv")
        rg = ResourceGroup(group, path=str(tmp_path))

        assert rg.group["profiles"] == root / "solar_profiles.csv"


class TestBuildResourceClusters:
    """Resource group JSONs may be spread across multiple folders."""

    def test_single_group_folder(self, tmp_path):
        g = tmp_path / "groups"
        g.mkdir()
        (g / "a.json").write_text(
            json.dumps({"technology": "utilitypv", "metadata": "meta.csv"})
        )
        (g / "meta.csv").write_text("id,region,capacity_mw\n1,A,10\n")

        builder = build_resource_clusters(group_path=g)

        assert len(builder.groups) == 1
        assert builder.groups[0].group["technology"] == "utilitypv"

    def test_multiple_group_folders(self, tmp_path):
        g1 = tmp_path / "groups_a"
        g1.mkdir()
        g2 = tmp_path / "groups_b"
        g2.mkdir()
        (g1 / "a.json").write_text(
            json.dumps({"technology": "utilitypv", "metadata": "meta.csv"})
        )
        (g2 / "b.json").write_text(
            json.dumps({"technology": "landbasedwind", "metadata": "meta.csv"})
        )
        (g1 / "meta.csv").write_text("id,region,capacity_mw\n1,A,10\n")
        (g2 / "meta.csv").write_text("id,region,capacity_mw\n2,A,20\n")

        builder = build_resource_clusters(group_path=[g1, g2])

        assert len(builder.groups) == 2
        assert {g.group["technology"] for g in builder.groups} == {
            "utilitypv",
            "landbasedwind",
        }

    def test_no_groups_returns_empty(self, monkeypatch):
        # CI sets RESOURCE_GROUPS via the environment (loaded into SETTINGS at
        # import time), so clear it to keep this test hermetic.
        import powergenome.params as params

        monkeypatch.setitem(params.SETTINGS, "RESOURCE_GROUPS", None)
        monkeypatch.setitem(params.SETTINGS, "RESOURCE_GROUP_PROFILES", None)
        builder = build_resource_clusters(group_path=None)
        assert len(builder.groups) == 0

    def test_manifest_is_ignored(self, tmp_path):
        g = tmp_path / "groups"
        g.mkdir()
        (g / "solar_group.json").write_text(
            json.dumps({"technology": "utilitypv", "metadata": "meta.csv"})
        )
        (g / "meta.csv").write_text("id,region,capacity_mw\n1,A,10\n")
        (g / "manifest.json").write_text(
            json.dumps(
                {
                    "manifest_version": 1,
                    "data_version": "example",
                    "files": ["solar_group.json", "meta.csv"],
                }
            )
        )

        builder = build_resource_clusters(group_path=g)

        assert len(builder.groups) == 1
        assert builder.groups[0].group["technology"] == "utilitypv"

    def test_nested_manifest_is_ignored_case_insensitively(self, tmp_path):
        g = tmp_path / "groups"
        nested = g / "bundle"
        nested.mkdir(parents=True)
        (g / "solar_group.json").write_text(
            json.dumps({"technology": "utilitypv", "metadata": "meta.csv"})
        )
        (g / "meta.csv").write_text("id,region,capacity_mw\n1,A,10\n")
        (nested / "MANIFEST.json").write_text(
            json.dumps({"manifest_version": 1, "files": []})
        )

        builder = build_resource_clusters(group_path=g)

        assert len(builder.groups) == 1

    def test_invalid_group_still_raises(self, tmp_path):
        g = tmp_path / "groups"
        g.mkdir()
        (g / "broken_group.json").write_text(json.dumps({"foo": "bar"}))

        with pytest.raises(ValueError, match="missing required keys"):
            build_resource_clusters(group_path=g)


class TestResourceGroupCacheSubfolder:
    @pytest.mark.parametrize(
        "paths, expected",
        [
            ("groups/wind", "groups_wind"),
            (Path("groups/wind"), "groups_wind"),
            ("groups\\wind", "groups_wind"),
            (["groups/wind", Path("groups/solar")], "groups_wind__groups_solar"),
            (None, "None"),
            ([], ""),
            (["a" * 126, "b" * 127], "a" * 126 + "__" + "b" * 127),
            ("\u00e9" * 127, "\u00e9" * 127),
        ],
    )
    def test_preserves_legacy_names_within_byte_limit(self, paths, expected):
        from powergenome.new_build import _resource_group_cache_subfolder

        assert _resource_group_cache_subfolder(paths) == expected

    @pytest.mark.parametrize(
        "paths",
        [
            ["a" * 126, "b" * 128],
            ["a" * 126, "\u00e9" * 64],
            Path("a" * 128) / ("b" * 128),
        ],
    )
    def test_hashes_names_exceeding_byte_limit(self, paths):
        from powergenome.new_build import _resource_group_cache_subfolder

        name = _resource_group_cache_subfolder(paths)

        assert re.fullmatch(r"resource_groups_[0-9a-f]{16}", name)
        assert len(name.encode("utf-8")) <= 255
        assert name == _resource_group_cache_subfolder(paths)

    def test_hash_uses_resolved_paths_and_preserves_order(self, tmp_path):
        from powergenome.new_build import _resource_group_cache_subfolder

        parent = tmp_path / ("a" * 100) / ("b" * 100)
        wind = parent / "wind" / "groups"
        solar = parent / "solar" / "groups"
        name = _resource_group_cache_subfolder([wind, solar])

        assert name == _resource_group_cache_subfolder(
            [str(wind), str(solar / ".." / "groups")]
        )
        assert name != _resource_group_cache_subfolder([solar, wind])
        assert name != _resource_group_cache_subfolder([wind, parent / "groups"])
        assert _resource_group_cache_subfolder(wind) == _resource_group_cache_subfolder(
            [str(wind)]
        )

    def test_hash_distinguishes_paths_before_separator_replacement(self, tmp_path):
        from powergenome.new_build import _resource_group_cache_subfolder

        parent = tmp_path / ("a" * 100) / ("b" * 100)

        assert _resource_group_cache_subfolder(
            parent / "wind" / "groups"
        ) != _resource_group_cache_subfolder(parent / "wind_groups")

    def test_long_resource_group_paths_cache_and_reuse_clusters(
        self, tmp_path, monkeypatch
    ):
        from powergenome import new_build

        group = tmp_path / "project" / ("resource_groups_" + "w" * 80)
        existing_group = (
            tmp_path
            / "checkouts"
            / ("worktree_" + "x" * 80)
            / "existing_resource_groups"
        )
        group.mkdir(parents=True)
        existing_group.mkdir(parents=True)
        (group / "wind.json").write_text(
            json.dumps(
                {
                    "technology": "landbasedwind",
                    "existing": False,
                    "metadata": "meta.csv",
                    "profiles": "profiles.parquet",
                }
            )
        )
        (group / "meta.csv").write_text(
            "region,capacity_mw,cpa_id,interconnect_annuity\nA,10,a1,1000\n"
        )
        pd.DataFrame({"a1": np.full(8760, 0.2)}).to_parquet(group / "profiles.parquet")
        (existing_group / "hydro.json").write_text(
            json.dumps(
                {"technology": "hydro", "existing": True, "metadata": "meta.csv"}
            )
        )
        (existing_group / "meta.csv").write_text("id,region,capacity_mw\n1,A,5\n")

        paths = [group, existing_group]
        legacy_name = "__".join(
            str(p).replace("/", "_").replace("\\", "_") for p in paths
        )
        assert len(legacy_name.encode("utf-8")) > 255
        settings = {
            "RESOURCE_GROUPS": paths,
            "input_folder": tmp_path / "inputs",
            "renewables_clusters": [{"region": "A", "technology": "landbasedwind"}],
        }
        df = pd.DataFrame(
            {"technology": ["LandbasedWind_Class1_Moderate"], "region": ["A"]}
        )

        result = new_build.add_renewables_clusters(
            df, "A", settings, cache_results=True, use_cache=False
        )

        (cache_folder,) = (tmp_path / "inputs" / "cluster_assignments").iterdir()
        assert len(cache_folder.name.encode("utf-8")) <= 255
        assert len(list(cache_folder.glob("*_cluster_data.parquet"))) == 1
        assert len(list(cache_folder.glob("*_site_assn.parquet"))) == 1
        assert (cache_folder / "hash_map.csv").is_file()
        assert result["Max_Cap_MW"].sum() == pytest.approx(10)

        def fail_recompute(*args, **kwargs):
            pytest.fail("Cached clusters should be reused, not recomputed")

        monkeypatch.setattr(new_build, "assign_site_cluster", fail_recompute)
        cached = new_build.add_renewables_clusters(
            df, "A", settings, cache_results=False, use_cache=True
        )
        pd.testing.assert_frame_equal(cached, result)


class TestZoneSetFilter:
    """One metadata file can hold several zone sets that reuse region names."""

    def write_group(self, folder, metadata):
        folder.mkdir()
        (folder / "hydro.json").write_text(
            json.dumps(
                {
                    "technology": "hydro",
                    "existing": True,
                    "metadata": "meta.csv",
                    "profiles": "profiles.parquet",
                }
            )
        )
        (folder / "meta.csv").write_text(metadata)
        pd.DataFrame(
            {
                "a1": np.full(8760, 0.2),
                "a2": np.full(8760, 0.6),
                "b": np.full(8760, 0.4),
            }
        ).to_parquet(folder / "profiles.parquet")
        return folder

    def test_zone_set_selects_rows_for_a_shared_region_name(self, tmp_path):
        group = self.write_group(
            tmp_path / "groups",
            "zone_set,region,capacity_mw,id\nz1,A,10,a1\nz2,A,30,a2\nz2,B,5,b\n",
        )

        def cluster(zone_set, regions):
            builder = build_resource_clusters(group_path=group, zone_set=zone_set)
            (rg,) = builder.find_groups(technology="hydro", existing=True)
            clusters = rg.get_clusters(regions=regions, max_clusters=1)
            return clusters["capacity_mw"].iloc[0], clusters["profile"].iloc[0][0]

        assert cluster("z1", ["A"]) == pytest.approx((10, 0.2))
        assert cluster("z2", ["A"]) == pytest.approx((30, 0.6))
        # Several zone sets need a zone_set setting, and it must be one of them.
        with pytest.raises(ValueError, match="holds zone sets \\['z1', 'z2'\\]"):
            cluster(None, ["A"])
        with pytest.raises(ValueError, match="zone_set 'z3' is not in"):
            cluster("z3", ["A"])

    def test_single_zone_set_needs_no_setting(self, tmp_path):
        group = self.write_group(
            tmp_path / "groups", "zone_set,region,capacity_mw,id\nz1,A,10,a1\n"
        )
        builder = build_resource_clusters(group_path=group)
        assert builder.groups[0].metadata.read()["id"].tolist() == ["a1"]
        builder = build_resource_clusters(group_path=group, zone_set="z2")
        with pytest.raises(ValueError, match="zone_set 'z2' is not in"):
            builder.groups[0].metadata.read()

    @pytest.mark.parametrize("suffix", ["csv", "parquet"])
    def test_partial_reads_check_zone_set(self, tmp_path, suffix):
        df = pd.DataFrame({"zone_set": ["z1", "z2"], "id": ["a1", "a2"]})
        path = tmp_path / f"meta.{suffix}"
        df.to_csv(path, index=False) if suffix == "csv" else df.to_parquet(path)
        with pytest.raises(ValueError, match="Set 'zone_set'"):
            ZoneSetTable(path=path).read(columns=["id"])
        assert ZoneSetTable(path=path, zone_set="z2").read(columns=["id"]).to_dict(
            "list"
        ) == {"id": ["a2"]}

    def test_metadata_without_zone_set_column_is_unfiltered(self, tmp_path):
        group = self.write_group(
            tmp_path / "groups", "region,capacity_mw,id\nA,10,a1\nA,30,a2\n"
        )
        builder = build_resource_clusters(group_path=group, zone_set="z1")
        assert builder.groups[0].metadata.read()["id"].tolist() == ["a1", "a2"]

    @pytest.mark.parametrize("suffix", ["csv", "parquet"])
    def test_table_filters_partial_and_cached_reads(self, tmp_path, suffix):
        df = pd.DataFrame(
            {"zone_set": ["z1", "z2", "z2"], "id": ["a1", "a2", "b"], "x": [1, 2, 3]}
        )
        path = tmp_path / f"meta.{suffix}"
        df.to_csv(path, index=False) if suffix == "csv" else df.to_parquet(path)

        table = Table(path=path, filters={"zone_set": "z2", "missing": 1})
        assert table.read(columns=["id"], cache=False).to_dict("list") == {
            "id": ["a2", "b"]
        }
        assert table.read()["id"].tolist() == ["a2", "b"]
        assert table.read(columns=["x"])["x"].tolist() == [2, 3]

    def test_in_memory_metadata_is_filtered(self):
        rg = ResourceGroup(
            {"technology": "hydro"},
            metadata=pd.DataFrame(
                {
                    "zone_set": ["z1", "z2"],
                    "id": [1, 2],
                    "region": "A",
                    "capacity_mw": 1,
                }
            ),
            zone_set="z2",
        )
        assert rg.metadata.read()["id"].tolist() == [2]

    def test_new_build_cache_key_depends_on_zone_set(self, tmp_path):
        """A cache warmed for one zone set must not be reused for another, and an
        unset zone set must leave the zone set out of the cache key."""
        from powergenome.new_build import (
            PROFILE_TRANSFORM_VERSION,
            add_renewables_clusters,
        )
        from powergenome.util import calculate_file_hash, hash_string_sha256

        group = tmp_path / "groups"
        group.mkdir()
        (group / "wind.json").write_text(
            json.dumps(
                {
                    "technology": "landbasedwind",
                    "existing": False,
                    "metadata": "meta.csv",
                    "profiles": "profiles.parquet",
                }
            )
        )
        (group / "meta.csv").write_text(
            "zone_set,region,capacity_mw,cpa_id,interconnect_annuity\n"
            "z1,A,10,a1,1000\nz2,A,30,a2,2000\n"
        )
        pd.DataFrame({"a1": np.full(8760, 0.2), "a2": np.full(8760, 0.6)}).to_parquet(
            group / "profiles.parquet"
        )

        df = pd.DataFrame(
            {"technology": ["LandbasedWind_Class1_Moderate"], "region": ["A"]}
        )
        cluster_def = {"region": "A", "technology": "landbasedwind"}

        def run(zone_set):
            settings = {
                "RESOURCE_GROUPS": group,
                "input_folder": tmp_path / "inputs",
                "renewables_clusters": [dict(cluster_def)],
            }
            if zone_set:
                settings["zone_set"] = zone_set
            out = add_renewables_clusters(
                df, "A", settings, cache_results=True, use_cache=True
            )
            return out["Max_Cap_MW"].dropna().sum()

        cache_folder = (
            tmp_path
            / "inputs"
            / "cluster_assignments"
            / str(group).replace("/", "_").replace("\\", "_")
        )
        assert run("z1") == pytest.approx(10)
        # Same region and technology, different zone set: must not reuse z1's cache.
        assert run("z2") == pytest.approx(30)
        assert len(list(cache_folder.glob("*_cluster_data.parquet"))) == 2

        # Unset zone set with several in the file is an error.
        with pytest.raises(ValueError, match="Set 'zone_set'"):
            run(None)

        # Unset zone set with one in the file: the key has no zone set suffix.
        (group / "meta.csv").write_text(
            "zone_set,region,capacity_mw,cpa_id,interconnect_annuity\n"
            "z1,A,10,a1,1000\n"
        )
        assert run(None) == pytest.approx(10)
        data_file_hash = (
            f"{calculate_file_hash(group / 'meta.csv')}_"
            f"{calculate_file_hash(group / 'profiles.parquet')}"
        )
        no_zone_set_key = hash_string_sha256(
            f"A_LandbasedWind_Class1_Moderate__technology_landbasedwind__UTC0"
            f"_weather_yearall_preclusterFalse_v{PROFILE_TRANSFORM_VERSION}"
            f"_file_{data_file_hash}"
        )
        assert (cache_folder / f"{no_zone_set_key}_cluster_data.parquet").exists()
        names = pd.read_csv(cache_folder / "hash_map.csv")["name"]
        assert names.str.endswith("_zone_setz1").sum() == 1
        assert names.str.endswith("_zone_setz2").sum() == 1
