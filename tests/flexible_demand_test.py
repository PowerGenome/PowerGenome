"""Tests for flexible demand loaded through the DataManager ``flexible_demand`` table."""

import logging

import numpy as np
import pandas as pd
import pytest

import powergenome.load_profiles as lp_mod
from powergenome.generators import GeneratorClusters
from powergenome.load_profiles import (
    add_flexible_demand,
    load_flexible_demand_profiles,
    resource_included_in_demand,
)
from powergenome.validate import (
    _check_flexible_demand_settings,
    _check_flexible_demand_table,
)

# ---------------------------------------------------------------------------
# Fake DataManager
# ---------------------------------------------------------------------------


def _apply_filters(df, filters):
    if not filters:
        return df
    keep = pd.Series(False, index=df.index)
    for conjunction in filters:
        mask = pd.Series(True, index=df.index)
        for col, op, val in conjunction:
            if op == "=":
                mask &= df[col] == val
            elif op == "in":
                mask &= df[col].isin(val)
        keep |= mask
    return df.loc[keep]


def _install_tables(monkeypatch, tables):
    """Serve ``tables`` ({name: DataFrame}) through load_profiles' get_data."""

    def fake_get_data(table_name, columns=None, filters=None, query=None):
        df = tables[table_name]
        if query is not None:
            if "DISTINCT weather_year" in query:
                return pd.DataFrame({"weather_year": sorted(df.weather_year.unique())})
            return pd.DataFrame({"name": list(df.columns)})
        out = _apply_filters(df, filters)
        if columns:
            out = out[[c for c in columns if c in out.columns]]
        return out.copy()

    monkeypatch.setattr(lp_mod, "get_data", fake_get_data)
    monkeypatch.setattr(lp_mod, "list_tables", lambda: list(tables))


def _long(resource=None, regions=("R1",), wy_hours=None, values=None, year=2030):
    """Long hourly rows. ``values(region, wy, hour)`` gives load_mw."""
    wy_hours = wy_hours or {None: 4}
    values = values or (lambda r, wy, h: float(h))
    rows = []
    for wy, n in wy_hours.items():
        for r in regions:
            for h in range(1, n + 1):
                row = {
                    "year": year,
                    "region": r,
                    "time_index": h,
                    "load_mw": values(r, wy, h),
                }
                if wy is not None:
                    row["weather_year"] = wy
                if resource is not None:
                    row["resource"] = resource
                rows.append(row)
    return pd.DataFrame(rows)


def _settings(**extra):
    s = {
        "model_regions": ["R1"],
        "model_year": 2030,
        "region_aggregations": {},
        "utc_offset": 0,
        "flexible_demand_resources": {2030: {"EV": {"fraction_shiftable": 0.5}}},
    }
    s.update(extra)
    return s


# ---------------------------------------------------------------------------
# load_flexible_demand_profiles
# ---------------------------------------------------------------------------


def test_load_table_single_year(monkeypatch):
    _install_tables(monkeypatch, {"flexible_demand": _long("EV")})
    profiles = load_flexible_demand_profiles(settings=_settings())
    assert list(profiles) == ["EV"]
    assert list(profiles["EV"].index) == [1, 2, 3, 4]
    np.testing.assert_allclose(profiles["EV"]["R1"], [1, 2, 3, 4])


def test_load_table_region_aggregation_and_utc(monkeypatch):
    flex = _long("EV", regions=("b1", "b2"))
    _install_tables(monkeypatch, {"flexible_demand": flex})
    settings = _settings(
        model_regions=["M1"], region_aggregations={"M1": ["b1", "b2"]}, utc_offset=1
    )
    profiles = load_flexible_demand_profiles(settings=settings)
    # b1 + b2 = 2h, then rolled forward one hour
    np.testing.assert_allclose(profiles["EV"]["M1"], [8, 2, 4, 6])


def test_load_table_filters_year_and_unconfigured_resources(monkeypatch):
    flex = pd.concat(
        [
            _long("EV"),
            _long("EV", year=2040, values=lambda r, wy, h: 99.0),
            _long("HP", values=lambda r, wy, h: 50.0),
        ]
    )
    _install_tables(monkeypatch, {"flexible_demand": flex})
    profiles = load_flexible_demand_profiles(settings=_settings())
    assert list(profiles) == ["EV"]
    np.testing.assert_allclose(profiles["EV"]["R1"], [1, 2, 3, 4])


def test_load_table_multiple_weather_years_matches_demand(monkeypatch):
    wy_hours = {2012: 3, 2013: 3}
    demand = _long(wy_hours=wy_hours, values=lambda r, wy, h: 100.0)
    flex = _long("EV", wy_hours=wy_hours, values=lambda r, wy, h: wy - 2000 + h)
    # Rows arrive out of order; renumbering must sort them.
    flex = flex.sample(frac=1, random_state=0)
    _install_tables(monkeypatch, {"demand": demand, "flexible_demand": flex})
    settings = _settings(weather_year=[2012, 2013])

    profiles = load_flexible_demand_profiles(settings=settings)
    load = lp_mod.make_load_curves(settings)

    assert profiles["EV"].index.equals(load.index)
    np.testing.assert_allclose(profiles["EV"]["R1"], [13, 14, 15, 14, 15, 16])


def test_load_table_weather_years_from_demand_table(monkeypatch):
    wy_hours = {2012: 2, 2013: 2}
    demand = _long(wy_hours=wy_hours, values=lambda r, wy, h: 100.0)
    flex = _long("EV", wy_hours=wy_hours, values=lambda r, wy, h: float(wy - 2011))
    _install_tables(monkeypatch, {"demand": demand, "flexible_demand": flex})

    profiles = load_flexible_demand_profiles(settings=_settings())

    np.testing.assert_allclose(profiles["EV"]["R1"], [1, 1, 2, 2])


def test_load_table_without_weather_year_repeats_each_weather_year(monkeypatch):
    demand = _long(wy_hours={2012: 3, 2013: 3}, values=lambda r, wy, h: 100.0)
    flex = _long("EV", wy_hours={None: 3})
    _install_tables(monkeypatch, {"demand": demand, "flexible_demand": flex})

    profiles = load_flexible_demand_profiles(settings=_settings())

    np.testing.assert_allclose(profiles["EV"]["R1"], [1, 2, 3, 1, 2, 3])


def test_load_table_multiple_scenarios_raises(monkeypatch):
    flex = pd.concat(
        [_long("EV").assign(scenario="low"), _long("EV").assign(scenario="high")]
    )
    _install_tables(monkeypatch, {"flexible_demand": flex})
    with pytest.raises(ValueError, match="multiple scenarios"):
        load_flexible_demand_profiles(settings=_settings())


def test_load_table_missing_resource_raises(monkeypatch):
    _install_tables(monkeypatch, {"flexible_demand": _long("HP")})
    with pytest.raises(ValueError, match=r"\['EV'\]"):
        load_flexible_demand_profiles(settings=_settings())


def test_load_table_missing_columns_raises(monkeypatch):
    _install_tables(monkeypatch, {"flexible_demand": _long()})  # no resource column
    with pytest.raises(ValueError, match="resource"):
        load_flexible_demand_profiles(settings=_settings())


def test_load_table_missing_model_region_warns(monkeypatch, caplog):
    _install_tables(monkeypatch, {"flexible_demand": _long("EV")})
    with caplog.at_level(logging.WARNING):
        profiles = load_flexible_demand_profiles(
            settings=_settings(model_regions=["R1", "R2"])
        )
    assert list(profiles["EV"].columns) == ["R1"]
    assert "['R2']" in caplog.text


def test_no_resources_for_year_returns_empty(monkeypatch):
    _install_tables(monkeypatch, {"flexible_demand": _long("EV")})
    settings = _settings(flexible_demand_resources={2040: {"EV": {}}})
    assert load_flexible_demand_profiles(settings=settings) == {}


def test_string_year_keys(monkeypatch):
    _install_tables(monkeypatch, {"flexible_demand": _long("EV")})
    settings = _settings(flexible_demand_resources={"2030": {"EV": {}}})
    assert list(load_flexible_demand_profiles(settings=settings)) == ["EV"]


# ---------------------------------------------------------------------------
# Legacy demand_response_fn
# ---------------------------------------------------------------------------


def _write_legacy_csv(path):
    header = pd.MultiIndex.from_tuples(
        [("EV", "2030", "base", "R1"), ("EV", "2030", "base", "R2")]
    )
    pd.DataFrame([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]], columns=header).to_csv(
        path, index=False
    )


def test_legacy_csv(monkeypatch, tmp_path, caplog):
    monkeypatch.setattr(lp_mod, "list_tables", lambda: [])
    _write_legacy_csv(tmp_path / "dr.csv")
    settings = _settings(
        input_folder=tmp_path, demand_response_fn="dr.csv", demand_response="base"
    )
    with caplog.at_level(logging.WARNING):
        profiles = load_flexible_demand_profiles(settings=settings)
    assert "deprecated" in caplog.text
    assert list(profiles["EV"].index) == [1, 2, 3]
    np.testing.assert_allclose(profiles["EV"]["R1"], [1, 2, 3])


def test_legacy_csv_multiple_weather_years_raises(monkeypatch, tmp_path):
    monkeypatch.setattr(lp_mod, "list_tables", lambda: [])
    _write_legacy_csv(tmp_path / "dr.csv")
    settings = _settings(
        input_folder=tmp_path,
        demand_response_fn="dr.csv",
        demand_response="base",
        weather_year=[2012, 2013],
    )
    with pytest.raises(ValueError, match="weather year"):
        load_flexible_demand_profiles(settings=settings)


def test_table_takes_precedence_over_legacy_csv(monkeypatch):
    _install_tables(monkeypatch, {"flexible_demand": _long("EV")})
    settings = _settings(input_folder=".", demand_response_fn="missing.csv")
    profiles = load_flexible_demand_profiles(settings=settings)
    np.testing.assert_allclose(profiles["EV"]["R1"], [1, 2, 3, 4])


# ---------------------------------------------------------------------------
# included_in_demand and add_flexible_demand
# ---------------------------------------------------------------------------


def test_included_in_demand_defaults_true():
    assert resource_included_in_demand(_settings(), "EV") is True


def test_included_in_demand_per_resource_overrides_legacy_flag():
    settings = _settings(
        flexible_demand_resources={2030: {"EV": {"included_in_demand": False}}},
        regional_load_includes_demand_response=True,
    )
    assert resource_included_in_demand(settings, "EV") is False


def test_included_in_demand_falls_back_to_legacy_flag(caplog):
    settings = _settings(regional_load_includes_demand_response=False)
    with caplog.at_level(logging.WARNING):
        assert resource_included_in_demand(settings, "EV") is False
    assert "deprecated" in caplog.text


def _wide(values, regions=("R1",)):
    return pd.DataFrame(
        {r: values for r in regions},
        index=pd.RangeIndex(1, len(values) + 1, name="time_index"),
        dtype=float,
    )


def test_add_flexible_demand_added_when_not_included():
    load = _wide([100.0, 100.0])
    settings = _settings(
        flexible_demand_resources={2030: {"EV": {"included_in_demand": False}}}
    )
    out = add_flexible_demand(load, {"EV": _wide([1.0, 2.0])}, settings)
    np.testing.assert_allclose(out["R1"], [101, 102])
    np.testing.assert_allclose(load["R1"], [100, 100])  # input not modified


def test_add_flexible_demand_unchanged_when_included(caplog):
    load = _wide([100.0, 100.0])
    with caplog.at_level(logging.WARNING):
        out = add_flexible_demand(load, {"EV": _wide([1.0, 2.0])}, _settings())
    pd.testing.assert_frame_equal(out, load)
    assert "larger than total demand" not in caplog.text


def test_add_flexible_demand_warns_when_included_exceeds_demand(caplog):
    load = _wide([1.0, 100.0])
    with caplog.at_level(logging.WARNING):
        add_flexible_demand(load, {"EV": _wide([5.0, 2.0])}, _settings())
    assert "larger than total demand" in caplog.text
    assert "'R1': 1" in caplog.text


def test_add_flexible_demand_length_mismatch_raises():
    with pytest.raises(ValueError, match="3 hours but demand has 2"):
        add_flexible_demand(
            _wide([1.0, 1.0]), {"EV": _wide([1.0, 1.0, 1.0])}, _settings()
        )


def test_pre_dg_load_curves_with_flexible_table(monkeypatch):
    wy_hours = {2012: 2, 2013: 2}
    demand = _long(wy_hours=wy_hours, values=lambda r, wy, h: 100.0)
    flex = pd.concat(
        [
            _long("EV", wy_hours=wy_hours, values=lambda r, wy, h: 1.0),
            _long("HP", wy_hours=wy_hours, values=lambda r, wy, h: float(h)),
        ]
    )
    _install_tables(monkeypatch, {"demand": demand, "flexible_demand": flex})
    monkeypatch.setattr(lp_mod, "load_usr_demand_profiles", lambda settings: None)
    settings = _settings(
        weather_year=[2012, 2013],
        flexible_demand_resources={
            2030: {
                "EV": {"fraction_shiftable": 0.5},  # included by default
                "HP": {"fraction_shiftable": 0.5, "included_in_demand": False},
            }
        },
    )

    gross = lp_mod.make_pre_dg_load_curves(settings=settings)

    np.testing.assert_allclose(gross["R1"], [101, 102, 101, 102])


# ---------------------------------------------------------------------------
# Generator rows
# ---------------------------------------------------------------------------


def _gen_clusters(settings, profiles):
    cls = GeneratorClusters.__wrapped__  # auto_fill_settings wraps the class
    gc = cls.__new__(cls)
    gc.settings = settings
    gc.flexible_demand_profiles = profiles
    return gc


def test_gen_rows_capacity_uses_peak_over_all_weather_years():
    profiles = {
        "EV": pd.DataFrame(
            {"R1": [1.0, 2.0, 4.0, 3.0], "R2": [0.0, 0.0, 0.0, 0.0]},
            index=pd.RangeIndex(1, 5, name="time_index"),
        )
    }
    settings = _settings(
        model_regions=["R1", "R2"],
        generator_columns=["Resource", "region", "Existing_Cap_MW"],
        flexible_demand_resources={
            2030: {
                "EV": {
                    "fraction_shiftable": 0.5,
                    "parameter_values": {"Max_Flexible_Demand_Delay": 5},
                }
            }
        },
    )
    rows = _gen_clusters(settings, profiles).create_demand_response_gen_rows()

    rows = rows.set_index("region")
    assert rows.loc["R1", "Existing_Cap_MW"] == 2.0
    assert rows.loc["R2", "Existing_Cap_MW"] == 0.0
    np.testing.assert_allclose(rows.loc["R1", "profile"], [0.25, 0.5, 1.0, 0.75])
    np.testing.assert_allclose(rows.loc["R2", "profile"], [0, 0, 0, 0])
    assert (rows["Max_Flexible_Demand_Delay"] == 5).all()
    assert (rows["technology"] == "EV").all()


def test_gen_rows_missing_fraction_shiftable_raises():
    profiles = {"EV": _wide([1.0, 2.0])}
    settings = _settings(
        generator_columns=["Resource", "region"],
        flexible_demand_resources={2030: {"EV": {}}},
    )
    with pytest.raises(KeyError, match="fraction_shiftable"):
        _gen_clusters(settings, profiles).create_demand_response_gen_rows()


def test_gen_rows_no_resources_for_year_is_empty():
    settings = _settings(flexible_demand_resources={2040: {"EV": {}}})
    assert _gen_clusters(settings, {}).create_demand_response_gen_rows().empty


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def _messages(results):
    return " | ".join(r.message for r in results)


def test_validate_good_settings():
    settings = _settings(
        flexible_demand_table="flex.csv",
        flexible_demand_resources={
            2030: {
                "EV": {
                    "fraction_shiftable": 0.5,
                    "included_in_demand": True,
                    "parameter_values": {"Max_Flexible_Demand_Delay": 2},
                }
            }
        },
    )
    assert _check_flexible_demand_settings(settings) == []


def test_validate_bad_settings():
    settings = _settings(
        flexible_demand_resources={
            2030: {
                "EV": {"fraction_shifable": 0.5, "included_in_demand": "yes"},
                "HP": {"fraction_shiftable": 1.5},
            }
        },
        regional_load_includes_demand_response=True,
    )
    msg = _messages(_check_flexible_demand_settings(settings))
    assert "Unknown key(s) ['fraction_shifable']" in msg
    assert "missing 'fraction_shiftable'" in msg
    assert "included_in_demand' must be true or false" in msg
    assert "between 0 and 1, got 1.5" in msg
    assert "no source of hourly flexible demand" in msg
    assert "'regional_load_includes_demand_response' is deprecated" in msg


class _FakeDM:
    def __init__(self, df):
        self.df = df
        self.available_tables = {"flexible_demand"}

    def get_data(self, table_name, filters=None, columns=None, query=None):
        if query.startswith("PRAGMA"):
            return pd.DataFrame({"name": list(self.df.columns)})
        cols = [c for c in ("resource", "year") if c in query]
        return self.df[cols].drop_duplicates()


def test_validate_table_missing_resource():
    dm = _FakeDM(_long("EV"))
    settings = _settings(
        flexible_demand_resources={
            2030: {"EV": {"fraction_shiftable": 0.5}, "HP": {"fraction_shiftable": 0.5}}
        }
    )
    results = _check_flexible_demand_table(settings, dm)
    assert len(results) == 1
    assert "['HP'] for 2030" in results[0].message


def test_validate_table_unused():
    dm = _FakeDM(_long("EV"))
    results = _check_flexible_demand_table(
        _settings(flexible_demand_resources=None), dm
    )
    assert "won't be used" in _messages(results)
