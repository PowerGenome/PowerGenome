"""
Test functions related to load profiles
"""

from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

import powergenome.load_profiles as lp_mod
from powergenome.database import DataManager
from powergenome.load_profiles import add_supplemental_demand
from powergenome.load_profiles import make_load_curves as _make_load_curves
from powergenome.load_profiles import subtract_distributed_generation


@pytest.fixture(autouse=True)
def _isolate_data_manager(monkeypatch):
    """Isolate ``load_profiles.list_tables`` from any DataManager state leaked by
    other test modules.

    Some test modules (e.g. ``fuel_test``) initialize the global DataManager
    singleton against the ``tests/test_system`` data folder, which registers a
    ``supplemental_demand`` table.  Tests in this module that call
    ``make_load_curves`` directly only patch ``get_data``, so without this the
    real ``list_tables()`` would report ``supplemental_demand`` and the fake
    ``get_data`` would serve demand rows as supplemental demand (double-counting
    every hour).  Default to *no* supplemental table; tests that exercise
    supplemental demand re-patch ``list_tables`` to register the table.
    """
    monkeypatch.setattr(lp_mod, "list_tables", lambda: [])


def _with_year_query(fake_get_data, years=(2020,)):
    """Wrap a fake ``get_data`` so it answers the distinct-``year`` query."""

    def wrapped(table_name, columns=None, filters=None, query=None):
        if query is not None and "DISTINCT year" in query:
            return pd.DataFrame({"year": list(years)})
        return fake_get_data(table_name, columns=columns, filters=filters, query=query)

    return wrapped


def test_subtract_distributed_generation_no_data(monkeypatch):
    # Setup baseline load
    load_curves = pd.DataFrame({"A": [10.0, 10.0, 10.0]})

    # Patch DG hourly gen to be empty
    monkeypatch.setattr(
        lp_mod,
        "get_distributed_gen_hourly_generation",
        lambda **kwargs: pd.DataFrame(),
    )

    out = subtract_distributed_generation(
        load_curves.copy(),
        model_year=2020,
        model_regions=["A"],
        region_aggregations=None,
        utc_offset=0,
        avg_distribution_loss=0.0,
    )

    pd.testing.assert_frame_equal(out, load_curves)


def test_subtract_distributed_generation_with_data(monkeypatch):
    # Baseline load
    load_curves = pd.DataFrame({"A": [100.0, 100.0, 100.0]})

    # DG hourly generation for region A
    dg = pd.DataFrame({"A": [10.0, 0.0, 5.0]})

    monkeypatch.setattr(
        lp_mod,
        "get_distributed_gen_hourly_generation",
        lambda **kwargs: dg,
    )

    out = subtract_distributed_generation(
        load_curves.copy(),
        model_year=2020,
        model_regions=["A"],
        region_aggregations=None,
        utc_offset=0,
        avg_distribution_loss=0.1,  # subtract DG * (1 + loss)
    )

    expected = pd.DataFrame({"A": [89.0, 100.0, 94.5]})
    pd.testing.assert_frame_equal(out, expected)


def test_make_load_curves_timezone_shift(monkeypatch):
    # Provide synthetic demand data via get_data
    def fake_get_data(table_name, columns=None, filters=None, query=None):
        # Query is "PRAGMA table_info('demand')"
        # Return a schema-like DataFrame with name column
        if query is not None:
            return pd.DataFrame({"name": ["year", "region", "time_index", "load_mw"]})

        # Simulate a single region with 4 hours
        return pd.DataFrame(
            {
                "year": [2020, 2020, 2020, 2020],
                "region": ["R1", "R1", "R1", "R1"],
                "time_index": [1, 2, 3, 4],
                "load_mw": [0.0, 1.0, 2.0, 3.0],
            }
        )

    monkeypatch.setattr(lp_mod, "get_data", _with_year_query(fake_get_data))

    settings = {
        "model_regions": ["R1"],
        "model_year": 2020,
        "region_aggregations": {},
        "utc_offset": 1,  # shift forward by one hour (np.roll +1)
    }

    out = _make_load_curves(settings)
    # Expect np.roll([0,1,2,3], 1) == [3,0,1,2]
    assert list(out["R1"]) == [3.0, 0.0, 1.0, 2.0]


def test_make_load_curves_with_weather_year(monkeypatch):
    """Test make_load_curves with weather_year filter."""

    def fake_get_data(table_name, columns=None, filters=None, query=None):
        # Query is "PRAGMA table_info('demand')"
        if query is not None:
            return pd.DataFrame(
                {"name": ["year", "region", "time_index", "load_mw", "weather_year"]}
            )

        # Simulate filtered data - only return 2012 data based on filters
        # The actual get_data would filter based on filters parameter
        return pd.DataFrame(
            {
                "year": [2020] * 4,
                "region": ["R1"] * 4,
                "time_index": [1, 2, 3, 4],
                "load_mw": [10.0, 20.0, 30.0, 40.0],
                "weather_year": [2012] * 4,
            }
        )

    monkeypatch.setattr(lp_mod, "get_data", _with_year_query(fake_get_data))

    settings = {
        "model_regions": ["R1"],
        "model_year": 2020,
        "region_aggregations": {},
        "utc_offset": 0,
        "weather_year": 2012,  # Filter to only 2012
    }

    out = _make_load_curves(settings)
    # Should have 4 rows renumbered to 1-4
    assert len(out) == 4
    assert list(out["R1"]) == [10.0, 20.0, 30.0, 40.0]


def test_make_load_curves_with_multiple_weather_years(monkeypatch):
    """Test make_load_curves with multiple weather years concatenated."""

    def fake_get_data(table_name, columns=None, filters=None, query=None):
        # Query is "PRAGMA table_info('demand')"
        if query is not None:
            return pd.DataFrame(
                {"name": ["year", "region", "time_index", "load_mw", "weather_year"]}
            )

        # Return data for both requested years (simulating filtering)
        return pd.DataFrame(
            {
                "year": [2020] * 8,
                "region": ["R1"] * 8,
                "time_index": [1, 2, 3, 4, 1, 2, 3, 4],
                "load_mw": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0],
                "weather_year": [2012] * 4 + [2013] * 4,
            }
        )

    monkeypatch.setattr(lp_mod, "get_data", _with_year_query(fake_get_data))

    settings = {
        "model_regions": ["R1"],
        "model_year": 2020,
        "region_aggregations": {},
        "utc_offset": 0,
        "weather_year": [2012, 2013],  # Request both years
    }

    out = _make_load_curves(settings)
    # Should concatenate both years with renumbered time_index (1-8)
    assert len(out) == 8
    # Values should be renumbered
    assert list(out["R1"]) == [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0]


def test_make_load_curves_missing_weather_year(monkeypatch):
    """Test make_load_curves raises error when requested weather_year is missing."""

    def fake_get_data(table_name, columns=None, filters=None, query=None):
        if query is not None:
            return pd.DataFrame(
                {"name": ["year", "region", "time_index", "load_mw", "weather_year"]}
            )

        # Only return 2012 data (simulating that 2015 is not available)
        return pd.DataFrame(
            {
                "year": [2020] * 4,
                "region": ["R1"] * 4,
                "time_index": [1, 2, 3, 4],
                "load_mw": [10.0, 20.0, 30.0, 40.0],
                "weather_year": [2012] * 4,
            }
        )

    monkeypatch.setattr(lp_mod, "get_data", _with_year_query(fake_get_data))

    settings = {
        "model_regions": ["R1"],
        "model_year": 2020,
        "region_aggregations": {},
        "utc_offset": 0,
        "weather_year": [2012, 2015],  # 2015 is not available
    }

    # Should raise ValueError about missing weather years
    with pytest.raises(ValueError, match="weather_years were requested"):
        _make_load_curves(settings)


def test_make_load_curves_with_single_element_list_weather_year(monkeypatch):
    """Test make_load_curves when weather_year is a single-element list."""

    def fake_get_data(table_name, columns=None, filters=None, query=None):
        if query is not None:
            return pd.DataFrame(
                {"name": ["year", "region", "time_index", "load_mw", "weather_year"]}
            )
        return pd.DataFrame(
            {
                "year": [2020] * 4,
                "region": ["R1"] * 4,
                "time_index": [1, 2, 3, 4],
                "load_mw": [10.0, 20.0, 30.0, 40.0],
                "weather_year": [2012] * 4,
            }
        )

    monkeypatch.setattr(lp_mod, "get_data", _with_year_query(fake_get_data))

    settings = {
        "model_regions": ["R1"],
        "model_year": 2020,
        "region_aggregations": {},
        "utc_offset": 0,
        "weather_year": [2012],  # Single-element list
    }

    out = _make_load_curves(settings)
    assert len(out) == 4
    assert list(out["R1"]) == [10.0, 20.0, 30.0, 40.0]


def test_make_load_curves_all_weather_years(monkeypatch):
    """Test make_load_curves when weather_year key is absent (load all years)."""

    def fake_get_data(table_name, columns=None, filters=None, query=None):
        if query is not None:
            # Distinct weather_year query path
            if "SELECT DISTINCT weather_year" in query:
                return pd.DataFrame({"weather_year": [2012, 2013]})
            # Schema introspection path
            if "PRAGMA" in query or "table_info" in query:
                return pd.DataFrame(
                    {
                        "name": [
                            "year",
                            "region",
                            "time_index",
                            "load_mw",
                            "weather_year",
                        ]
                    }
                )
        # Return data containing both weather years
        return pd.DataFrame(
            {
                "year": [2020] * 8,
                "region": ["R1"] * 8,
                "time_index": [1, 2, 3, 4, 1, 2, 3, 4],
                "load_mw": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0],
                "weather_year": [2012] * 4 + [2013] * 4,
            }
        )

    monkeypatch.setattr(lp_mod, "get_data", _with_year_query(fake_get_data))

    settings = {
        "model_regions": ["R1"],
        "model_year": 2020,
        "region_aggregations": {},
        "utc_offset": 0,
        # No weather_year key
    }

    out = _make_load_curves(settings)
    # Expect concatenated all years (renumbered 1-8)
    assert len(out) == 8
    assert list(out["R1"]) == [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0]


@pytest.mark.parametrize("weather_year", [None, [2013, 2012]])
def test_make_load_curves_weather_years_ascending(monkeypatch, weather_year):
    """Load is stacked in ascending weather-year order, like PV and resource profiles.

    Neither an unordered ``SELECT DISTINCT`` nor an unsorted ``weather_year``
    setting may change the order, or load would run against another year's
    weather. Rows also arrive with hours shuffled inside each weather year, and
    hours must come out in ``time_index`` order within each year.
    """

    def fake_get_data(table_name, columns=None, filters=None, query=None):
        if query is not None:
            if "SELECT DISTINCT weather_year" in query:
                return pd.DataFrame({"weather_year": [2013, 2012]})
            return pd.DataFrame(
                {"name": ["year", "region", "time_index", "load_mw", "weather_year"]}
            )
        return pd.DataFrame(
            {
                "year": [2020] * 8,
                "region": ["R1"] * 8,
                "time_index": [3, 1, 4, 2, 2, 4, 1, 3],
                "load_mw": [70.0, 50.0, 80.0, 60.0, 20.0, 40.0, 10.0, 30.0],
                "weather_year": [2013] * 4 + [2012] * 4,
            }
        )

    monkeypatch.setattr(lp_mod, "get_data", _with_year_query(fake_get_data))

    settings = {
        "model_regions": ["R1"],
        "model_year": 2020,
        "region_aggregations": {},
        "utc_offset": 0,
    }
    if weather_year is not None:
        settings["weather_year"] = weather_year

    out = _make_load_curves(settings)
    assert list(out["R1"]) == [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0]


# ---------------------------------------------------------------------------
# Tests for supplemental demand (integrated into make_load_curves)
#
# Supplemental demand is now applied INSIDE make_load_curves in long format
# (before hours are renumbered and base regions aggregated), so these tests
# exercise the full pipeline via make_load_curves with a fake get_data that
# serves both the `demand` and `supplemental_demand` tables.
# ---------------------------------------------------------------------------


def _make_supp_get_data(demand, supp, demand_cols, supp_cols):
    """Build a fake get_data serving the demand and supplemental_demand tables.

    The fake mirrors the DataManager's behavior well enough for these tests:
    a ``query`` returns the table schema (PRAGMA) and filters are applied in DNF
    form. The caller is responsible for pre-filtering ``supp`` when modeling
    DataManager-level (dict-format) filters like ``scenario``.
    """

    def fake_get_data(table_name, columns=None, filters=None, query=None):
        if query is not None:
            if "DISTINCT year" in query:
                data = demand if table_name == "demand" else supp
                return pd.DataFrame({"year": sorted(data["year"].dropna().unique())})
            if table_name == "demand" and "DISTINCT weather_year" in query:
                # make_load_curves asks for one planning year at a time.
                year = int(query.split("year =")[1].split()[0])
                demand_year = demand.loc[demand["year"] == year]
                return pd.DataFrame(
                    {
                        "weather_year": sorted(
                            demand_year["weather_year"].dropna().unique()
                        )
                    }
                )
            cols = demand_cols if table_name == "demand" else supp_cols
            return pd.DataFrame({"name": cols}).astype(object)
        data = demand if table_name == "demand" else supp
        df = data.copy()
        if filters:
            # DataManager filters are DNF: OR-of-AND conjunctions.
            keep = pd.Series(False, index=df.index)
            for conjunction in filters:
                mask = pd.Series(True, index=df.index)
                for col, op, val in conjunction:
                    if op == "=":
                        mask &= df[col] == val
                    elif op == "in":
                        mask &= df[col].isin(val)
                    elif op == "!=":
                        mask &= df[col] != val
                keep |= mask
            df = df.loc[keep]
        return df

    return fake_get_data


def _base_load_curves(n_hours=4, regions=("R1", "R2"), base_load=100.0):
    """Helper: build a simple wide load_curves DataFrame (WIDE-path tests)."""
    idx = pd.RangeIndex(1, n_hours + 1, name="time_index")
    return pd.DataFrame(
        {r: [base_load] * n_hours for r in regions},
        index=idx,
        dtype=float,
    )


def _long_load(wy_hours, base_load, regions=("R1",), model_year=2030):
    """Build a long demand frame: one row per (region, wy, hour).

    ``wy_hours`` maps weather year -> number of hours in that year, so years can
    have different lengths (e.g. leap vs non-leap).
    """
    rows = []
    for wy, n in wy_hours.items():
        for r in regions:
            for h in range(1, n + 1):
                rows.append((model_year, r, wy, h, base_load))
    return pd.DataFrame(
        rows,
        columns=["year", "region", "weather_year", "time_index", "load_mw"],
    )


DEMAND_COLS = ["year", "region", "time_index", "load_mw", "weather_year"]
SUPP_COLS = ["region", "time_index", "load_mw"]


def _run_make_load_curves(
    monkeypatch,
    demand,
    supp=None,
    supp_cols=None,
    model_regions=("R1",),
    region_aggregations=None,
    weather_year=None,
    model_year=2030,
    **extra,
):
    """Run make_load_curves with fake demand + (optional) supplemental tables."""
    monkeypatch.setattr(
        lp_mod,
        "list_tables",
        lambda: ["supplemental_demand"] if supp is not None else [],
    )
    monkeypatch.setattr(
        lp_mod,
        "get_data",
        _make_supp_get_data(
            demand,
            supp if supp is not None else pd.DataFrame(),
            DEMAND_COLS,
            supp_cols if supp_cols is not None else SUPP_COLS,
        ),
    )
    settings = {
        "model_regions": list(model_regions),
        "model_year": model_year,
        "region_aggregations": region_aggregations or {},
        "utc_offset": 0,
    }
    if weather_year is not None:
        settings["weather_year"] = weather_year
    settings.update(extra)
    return _make_load_curves(settings)


@pytest.mark.parametrize("user_wide", [False, True])
@pytest.mark.parametrize("dg_as_resource", [False, True])
def test_pre_dg_load_curves_supplemental_and_net_parity(
    monkeypatch, user_wide, dg_as_resource
):
    """Both demand paths add supplements once and preserve default net output."""
    demand = _long_load({2012: 2}, 100.75, regions=("b1", "R2"))
    demand.loc[demand.region == "R2", "load_mw"] = 200.5
    supp = pd.DataFrame(
        {
            "year": [2030, 2030, 2040],
            "region": ["b1", "R2", "b1"],
            "time_index": ["all", 2, "all"],
            "load_mw": [5.25, 3.25, 999.0],
        }
    )
    monkeypatch.setattr(lp_mod, "list_tables", lambda: ["supplemental_demand"])
    monkeypatch.setattr(
        lp_mod,
        "get_data",
        _make_supp_get_data(demand, supp, DEMAND_COLS, list(supp.columns)),
    )
    user_demand = pd.DataFrame(
        {"M1": [100.75, 100.75], "R2": [200.5, 200.5]},
        index=pd.RangeIndex(1, 3, name="time_index"),
    )
    original_user_demand = user_demand.copy(deep=True)
    monkeypatch.setattr(
        lp_mod,
        "load_usr_demand_profiles",
        lambda settings: user_demand if user_wide else None,
    )
    settings = {
        "model_regions": ["R2", "M1"],
        "region_aggregations": {"M1": ["b1"]},
        "model_year": 2030,
        "weather_year": 2012,
        "utc_offset": 0,
        "avg_distribution_loss": 0.1,
        "dg_as_resource": dg_as_resource,
    }
    get_dg = Mock(return_value=pd.DataFrame({"M1": [10.0, 20.0], "R2": [2.0, 4.0]}))
    monkeypatch.setattr(lp_mod, "get_distributed_gen_hourly_generation", get_dg)

    gross = lp_mod.make_pre_dg_load_curves(settings=settings)
    assert list(gross.columns) == ["R2", "M1"]
    np.testing.assert_allclose(gross["M1"], [106.0, 106.0])
    np.testing.assert_allclose(gross["R2"], [200.5, 203.75])
    get_dg.assert_not_called()
    original_gross = gross.copy(deep=True)

    default_net = lp_mod.make_final_load_curves(settings=settings)
    make_gross = Mock(side_effect=AssertionError("Gross demand was rebuilt"))
    monkeypatch.setattr(lp_mod, "make_pre_dg_load_curves", make_gross)
    reused_net = lp_mod.make_final_load_curves(
        settings=settings, load_curves_before_dg=gross
    )

    pd.testing.assert_frame_equal(default_net, reused_net)
    np.testing.assert_array_equal(
        reused_net.to_numpy(),
        [[200, 106], [203, 106]] if dg_as_resource else [[198, 95], [199, 84]],
    )
    pd.testing.assert_frame_equal(gross, original_gross)
    pd.testing.assert_frame_equal(user_demand, original_user_demand)
    make_gross.assert_not_called()
    if dg_as_resource:
        get_dg.assert_not_called()
    else:
        assert get_dg.call_count == 2
        assert get_dg.call_args.kwargs == {
            "year": 2030,
            "weather_year": 2012,
            "regions": ["R2", "M1"],
            "region_aggregations": {"M1": ["b1"]},
            "tz_offset": 0,
        }


def test_final_load_curves_builds_gross_when_omitted(monkeypatch):
    """The existing call signature builds gross demand with the explicit settings."""
    gross = pd.DataFrame({"R1": [100.75, 101.25]})
    make_gross = Mock(return_value=gross)
    monkeypatch.setattr(lp_mod, "make_pre_dg_load_curves", make_gross)
    settings = {"model_regions": ["R1"], "dg_as_resource": True}

    net = lp_mod.make_final_load_curves(data_location="data", settings=settings)

    make_gross.assert_called_once_with(data_location="data", settings=settings)
    np.testing.assert_array_equal(net["R1"], [100, 101])
    np.testing.assert_allclose(gross["R1"], [100.75, 101.25])


def test_pre_dg_load_curves_model_and_weather_years(monkeypatch):
    """Gross demand retains planning/weather-year filtering, aggregation, and offset."""
    demand = _long_load({2012: 2, 2013: 3, 2014: 1}, 10.25, regions=("b1", "b2"))
    demand.loc[demand.weather_year == 2013, "load_mw"] = 20.75
    demand = pd.concat(
        [
            demand,
            _long_load({2012: 2}, 999.0, regions=("b1", "b2"), model_year=2040),
        ],
        ignore_index=True,
    )
    monkeypatch.setattr(
        lp_mod,
        "get_data",
        _make_supp_get_data(demand, pd.DataFrame(), DEMAND_COLS, SUPP_COLS),
    )
    monkeypatch.setattr(lp_mod, "load_usr_demand_profiles", lambda settings: None)
    settings = {
        "model_regions": ["M1"],
        "region_aggregations": {"M1": ["b1", "b2"]},
        "model_year": 2030,
        "weather_year": [2012, 2013],
        "utc_offset": 1,
    }

    gross = lp_mod.make_pre_dg_load_curves(settings=settings)

    assert list(gross.index) == [1, 2, 3, 4, 5]
    np.testing.assert_allclose(gross["M1"], [41.5, 20.5, 20.5, 41.5, 41.5])


@pytest.mark.parametrize("includes_response", [False, True])
def test_pre_dg_load_curves_demand_response(monkeypatch, includes_response):
    """Demand response is included in gross demand only when not already present."""
    user_demand = _base_load_curves(n_hours=2, regions=("R1",), base_load=100.25)
    original = user_demand.copy(deep=True)
    monkeypatch.setattr(
        lp_mod, "load_usr_demand_profiles", lambda settings: user_demand
    )
    response = Mock(return_value=pd.DataFrame({"R1": [1.5, 2.5]}))
    monkeypatch.setattr(lp_mod, "make_demand_response_profiles", response)
    settings = {
        "model_regions": ["R1"],
        "model_year": 2030,
        "input_folder": ".",
        "demand_response_fn": "response.csv",
        "demand_response": {},
        "flexible_demand_resources": {2030: {"EV": {}}},
        "regional_load_includes_demand_response": includes_response,
    }

    gross = lp_mod.make_pre_dg_load_curves(settings=settings)

    np.testing.assert_allclose(
        gross["R1"], [100.25, 100.25] if includes_response else [101.75, 102.75]
    )
    assert response.call_count == (0 if includes_response else 1)
    pd.testing.assert_frame_equal(user_demand, original)


def test_pre_dg_load_curves_electrification(monkeypatch):
    """Electrification is aggregated to model regions before gross demand is reused."""
    user_demand = _base_load_curves(n_hours=2, regions=("M1",), base_load=100.25)
    original = user_demand.copy(deep=True)
    monkeypatch.setattr(
        lp_mod, "load_usr_demand_profiles", lambda settings: user_demand
    )
    flex = Mock(
        return_value=pd.DataFrame(
            {
                "region": ["b1", "b1", "b2", "b2"],
                "time_index": [1, 2, 1, 2],
                "load_mw": [1.5, 2.5, 3.0, 4.0],
            }
        )
    )
    monkeypatch.setattr(lp_mod, "electrification_profiles", flex)
    settings = {
        "model_regions": ["M1"],
        "region_aggregations": {"M1": ["b1", "b2"]},
        "model_year": 2030,
        "electrification_stock_fn": "stock.csv",
        "electrification_scenario": "high",
        "utc_offset": -5,
        "EFS_DATA": "efs_data",
        "dg_as_resource": True,
    }

    gross = lp_mod.make_pre_dg_load_curves(settings=settings)
    net = lp_mod.make_final_load_curves(settings=settings, load_curves_before_dg=gross)

    np.testing.assert_allclose(gross["M1"], [104.75, 106.75])
    np.testing.assert_array_equal(net["M1"], [104, 106])
    flex.assert_called_once_with(
        "stock.csv", 2030, "high", ["b1", "b2"], -5, "efs_data"
    )
    pd.testing.assert_frame_equal(user_demand, original)


def test_make_load_curves_supp_no_table(monkeypatch):
    """No supplemental_demand table -> load_curves unchanged."""
    demand = _long_load({2012: 4}, 100.0)
    out = _run_make_load_curves(monkeypatch, demand, weather_year=[2012])
    assert list(out["R1"]) == [100.0] * 4


def test_make_load_curves_supp_missing_required_columns(monkeypatch):
    """Missing required columns (region/time_index/load_mw) raise a descriptive error."""
    supp = pd.DataFrame({"region": ["R1"], "load_mw": [50.0]})
    demand = _long_load({2012: 4}, 100.0)
    with pytest.raises(ValueError, match="time_index"):
        _run_make_load_curves(
            monkeypatch,
            demand,
            supp=supp,
            supp_cols=["region", "load_mw"],
            weather_year=[2012],
        )


def test_make_load_curves_supp_empty_table(monkeypatch):
    """An empty supplemental_demand table leaves load_curves unchanged."""
    supp = pd.DataFrame(columns=["region", "time_index", "load_mw"])
    demand = _long_load({2012: 4}, 100.0)
    out = _run_make_load_curves(
        monkeypatch,
        demand,
        supp=supp,
        weather_year=[2012],
    )
    assert list(out["R1"]) == [100.0] * 4


def test_make_load_curves_supp_no_wy_col_all_hours(monkeypatch):
    """all_hours expansion when the supplemental table has no weather_year column."""
    supp = pd.DataFrame(
        {"region": ["R1"], "time_index": ["all_hours"], "load_mw": [50.0]}
    )
    demand = _long_load({2012: 4}, 100.0)
    out = _run_make_load_curves(
        monkeypatch,
        demand,
        supp=supp,
        weather_year=[2012],
    )
    assert list(out["R1"]) == [150.0] * 4


def test_make_load_curves_supp_no_wy_col_specific_ti(monkeypatch):
    """A specific time_index without a weather_year column hits only that hour."""
    supp = pd.DataFrame({"region": ["R1"], "time_index": [2], "load_mw": [30.0]})
    demand = _long_load({2012: 4}, 100.0)
    out = _run_make_load_curves(
        monkeypatch,
        demand,
        supp=supp,
        weather_year=[2012],
    )
    assert list(out["R1"]) == [100.0, 130.0, 100.0, 100.0]


def test_make_load_curves_supp_year_filter(monkeypatch):
    """Rows with a year column are filtered to model_year."""
    supp = pd.DataFrame(
        {
            "year": [2030, 2035],
            "region": ["R1", "R1"],
            "time_index": ["all_hours", "all_hours"],
            "load_mw": [10.0, 999.0],
        }
    )
    demand = _long_load({2012: 4}, 100.0)
    # The fake get_data applies the year='=' filter for us.
    out = _run_make_load_curves(
        monkeypatch,
        demand,
        supp=supp,
        supp_cols=["year", "region", "time_index", "load_mw"],
        weather_year=[2012],
        model_year=2030,
    )
    assert list(out["R1"]) == [110.0] * 4


def test_make_load_curves_supp_base_region(monkeypatch):
    """Supplemental demand can name a BASE region (mapped to the aggregated model region)."""
    demand = _long_load({2012: 4}, 10.0, regions=("b1", "b2"))
    # Base region b1, supplemental 5 per hour. M1 = b1 + b2 when aggregated.
    supp = pd.DataFrame(
        {
            "region": ["b1"],
            "time_index": ["all_hours"],
            "load_mw": [5.0],
            "weather_year": [2012],
        }
    )
    out = _run_make_load_curves(
        monkeypatch,
        demand,
        supp=supp,
        supp_cols=["region", "time_index", "load_mw", "weather_year"],
        model_regions=("M1",),
        region_aggregations={"M1": ["b1", "b2"]},
        weather_year=[2012],
    )
    # Each hour: (b1 10 + supp 5) + b2 10 = 25
    assert list(out["M1"]) == [25.0] * 4


def test_make_load_curves_supp_model_region(monkeypatch):
    """Supplemental demand can name a MODEL region (mapped to its first base region)."""
    demand = _long_load({2012: 4}, 10.0, regions=("b1", "b2"))
    # Model region M1 -> added to first base region b1 (adds exactly the
    # supplemental amount to the summed aggregate profile).
    supp = pd.DataFrame(
        {
            "region": ["M1"],
            "time_index": ["all_hours"],
            "load_mw": [7.0],
            "weather_year": [2012],
        }
    )
    out = _run_make_load_curves(
        monkeypatch,
        demand,
        supp=supp,
        supp_cols=["region", "time_index", "load_mw", "weather_year"],
        model_regions=("M1",),
        region_aggregations={"M1": ["b1", "b2"]},
        weather_year=[2012],
    )
    # Each hour: (b1 10 + supp 7) + b2 10 = 27
    assert list(out["M1"]) == [27.0] * 4


def test_make_load_curves_supp_unknown_region(monkeypatch):
    """Supplemental demand for an unmapped region is skipped with a warning."""
    demand = _long_load({2012: 4}, 100.0)
    supp = pd.DataFrame(
        {"region": ["Z9"], "time_index": ["all_hours"], "load_mw": [500.0]}
    )
    out = _run_make_load_curves(
        monkeypatch,
        demand,
        supp=supp,
        weather_year=[2012],
    )
    assert list(out["R1"]) == [100.0] * 4


def test_make_load_curves_supp_unequal_wy_lengths(monkeypatch):
    """Supplemental demand lands in the correct per-weather-year hours with NO
    fixed weather-year-length assumption (2012=4h, 2013=5h)."""
    demand = _long_load({2012: 4, 2013: 5}, 100.0)
    supp = pd.DataFrame(
        {
            "region": ["R1", "R1"],
            "time_index": ["all_hours", "all_hours"],
            "load_mw": [20.0, 300.0],
            "weather_year": [2012, 2013],
        }
    )
    out = _run_make_load_curves(
        monkeypatch,
        demand,
        supp=supp,
        supp_cols=["region", "time_index", "load_mw", "weather_year"],
        weather_year=[2012, 2013],
    )
    # Renumbered hours: 2012 block = 1..4 (100+20), 2013 block = 5..9 (100+300).
    assert list(out["R1"]) == [120.0] * 4 + [400.0] * 5


def test_make_load_curves_supp_blank_wy_skipped(monkeypatch):
    """Rows with a blank weather_year are skipped, not tiled or applied."""
    supp = pd.DataFrame(
        {
            "region": ["R1"],
            "time_index": ["all_hours"],
            "load_mw": [50.0],
            "weather_year": [None],
        }
    )
    demand = _long_load({2012: 4, 2013: 4}, 100.0)
    out = _run_make_load_curves(
        monkeypatch,
        demand,
        supp=supp,
        supp_cols=["region", "time_index", "load_mw", "weather_year"],
        weather_year=[2012, 2013],
    )
    assert list(out["R1"]) == [100.0] * 8


def test_make_load_curves_supp_coverage_raises(monkeypatch):
    """A weather year in load data not covered by the table raises ValueError."""
    supp = pd.DataFrame(
        {
            "region": ["R1"],
            "time_index": ["all_hours"],
            "load_mw": [50.0],
            "weather_year": [2012],
        }
    )
    demand = _long_load({2012: 4, 2013: 4}, 100.0)
    with pytest.raises(ValueError, match="does not cover weather year"):
        _run_make_load_curves(
            monkeypatch,
            demand,
            supp=supp,
            supp_cols=["region", "time_index", "load_mw", "weather_year"],
            weather_year=[2012, 2013],
        )


def test_make_load_curves_supp_no_wy_col_no_error(monkeypatch):
    """No weather_year column in the supplemental table -> no coverage check."""
    supp = pd.DataFrame(
        {"region": ["R1"], "time_index": ["all_hours"], "load_mw": [50.0]}
    )
    demand = _long_load({2012: 4, 2013: 4}, 100.0)
    out = _run_make_load_curves(
        monkeypatch,
        demand,
        supp=supp,
        weather_year=[2012, 2013],
    )
    assert list(out["R1"]) == [150.0] * 8


def test_make_load_curves_supp_specific_wy_unknown_raises(monkeypatch):
    """A specific weather_year that cannot be resolved to a load weather year
    raises a descriptive ValueError telling the user to set `weather_year`."""
    # An "all" row covers both years so the coverage check passes, then the
    # specific 2015 row hits the unresolvable-year error.
    supp = pd.DataFrame(
        {
            "region": ["R1", "R1"],
            "time_index": ["all_hours", "all_hours"],
            "load_mw": [10.0, 50.0],
            "weather_year": ["all", 2015],
        }
    )
    demand = _long_load({2012: 4, 2013: 4}, 100.0)
    with pytest.raises(ValueError) as exc_info:
        _run_make_load_curves(
            monkeypatch,
            demand,
            supp=supp,
            supp_cols=["region", "time_index", "load_mw", "weather_year"],
            weather_year=[2012, 2013],
        )
    err = str(exc_info.value)
    assert "cites weather_year 2015" in err
    assert "Set `weather_year`" in err


def test_make_load_curves_supp_all_alias(monkeypatch):
    """time_index='all' behaves like 'all_hours'."""
    supp = pd.DataFrame({"region": ["R1"], "time_index": ["all"], "load_mw": [25.0]})
    demand = _long_load({2012: 4}, 100.0)
    out = _run_make_load_curves(
        monkeypatch,
        demand,
        supp=supp,
        weather_year=[2012],
    )
    assert list(out["R1"]) == [125.0] * 4


def test_make_load_curves_supp_all_hours_alias_upper(monkeypatch):
    """time_index matching is case-insensitive."""
    supp = pd.DataFrame(
        {"region": ["R1"], "time_index": ["ALL_HOURS"], "load_mw": [25.0]}
    )
    demand = _long_load({2012: 4}, 100.0)
    out = _run_make_load_curves(
        monkeypatch,
        demand,
        supp=supp,
        weather_year=[2012],
    )
    assert list(out["R1"]) == [125.0] * 4


def test_make_load_curves_supp_specific_ti_with_wy(monkeypatch):
    """A specific time_index + specific weather_year hits only that block's hour."""
    supp = pd.DataFrame(
        {
            "region": ["R1", "R1"],
            "time_index": [2, "all_hours"],
            "load_mw": [15.0, 0.0],
            "weather_year": [2012, 2013],
        }
    )
    demand = _long_load({2012: 4, 2013: 4}, 100.0)
    out = _run_make_load_curves(
        monkeypatch,
        demand,
        supp=supp,
        supp_cols=["region", "time_index", "load_mw", "weather_year"],
        weather_year=[2012, 2013],
    )
    # Hour 2 of 2012 block (renumbered 2) gets +15; the 2013 block is +0.
    assert list(out["R1"]) == [100.0, 115.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0]


def test_make_load_curves_supp_all_wy_expansion(monkeypatch):
    """weather_year='all' expands to EVERY weather year present in the load data."""
    supp = pd.DataFrame(
        {
            "region": ["R1"],
            "time_index": ["all_hours"],
            "load_mw": [10.0],
            "weather_year": ["all"],
        }
    )
    demand = _long_load({2012: 4, 2013: 5}, 100.0)
    out = _run_make_load_curves(
        monkeypatch,
        demand,
        supp=supp,
        supp_cols=["region", "time_index", "load_mw", "weather_year"],
        weather_year=[2012, 2013],
    )
    assert list(out["R1"]) == [110.0] * 9


def test_make_load_curves_supp_all_wy_expansion_no_setting(monkeypatch):
    """weather_year='all' expands to every weather year when the weather_year
    setting is absent (years discovered from the demand table)."""
    supp = pd.DataFrame(
        {
            "region": ["R1"],
            "time_index": ["all_hours"],
            "load_mw": [10.0],
            "weather_year": ["all"],
        }
    )
    demand = _long_load({2012: 4, 2013: 4}, 100.0)
    out = _run_make_load_curves(
        monkeypatch,
        demand,
        supp=supp,
        supp_cols=["region", "time_index", "load_mw", "weather_year"],
        # No weather_year setting: make_load_curves discovers years via a
        # DISTINCT query on the demand table, which the fake handles.
    )
    assert list(out["R1"]) == [110.0] * 8


def test_make_load_curves_supp_multiple_scenarios_raises(monkeypatch):
    """Multiple scenarios without selection raise a descriptive ValueError."""
    supp = pd.DataFrame(
        {
            "region": ["R1", "R1"],
            "time_index": ["all_hours", "all_hours"],
            "load_mw": [100.0, 200.0],
            "scenario": ["low_demand", "high_demand"],
        }
    )
    demand = _long_load({2012: 4}, 100.0)
    with pytest.raises(ValueError, match="multiple scenarios"):
        _run_make_load_curves(
            monkeypatch,
            demand,
            supp=supp,
            supp_cols=["region", "time_index", "load_mw", "scenario"],
            weather_year=[2012],
        )


def test_make_load_curves_supp_error_shows_scenario_options(monkeypatch):
    """Error message lists the available scenario names and the settings key."""
    supp = pd.DataFrame(
        {
            "region": ["R1", "R1"],
            "time_index": ["all_hours", "all_hours"],
            "load_mw": [100.0, 200.0],
            "scenario": ["baseline", "high_data_center"],
        }
    )
    demand = _long_load({2012: 4}, 100.0)
    with pytest.raises(ValueError) as exc_info:
        _run_make_load_curves(
            monkeypatch,
            demand,
            supp=supp,
            supp_cols=["region", "time_index", "load_mw", "scenario"],
            weather_year=[2012],
        )
    error_msg = str(exc_info.value)
    assert "baseline" in error_msg
    assert "high_data_center" in error_msg
    assert "supplemental_demand_table" in error_msg
    assert "scenario:" in error_msg


def test_make_load_curves_supp_single_scenario_no_error(monkeypatch):
    """A single scenario in the table (after filtering) proceeds without error."""
    supp = pd.DataFrame(
        {
            "region": ["R1", "R1"],
            "time_index": ["all_hours", "all_hours"],
            "load_mw": [50.0, 50.0],
            "scenario": ["high_data_center", "high_data_center"],
        }
    )
    demand = _long_load({2012: 4}, 100.0)
    out = _run_make_load_curves(
        monkeypatch,
        demand,
        supp=supp,
        supp_cols=["region", "time_index", "load_mw", "scenario"],
        weather_year=[2012],
    )
    # 50 + 50 = 100 MW added to every hour.
    assert list(out["R1"]) == [200.0] * 4


def test_supp_wide_path_no_wy_col_all_hours(monkeypatch):
    """The slim WIDE variant (user-supplied load path) still applies all_hours."""
    supp = pd.DataFrame(
        {"region": ["R1"], "time_index": ["all_hours"], "load_mw": [50.0]}
    )
    monkeypatch.setattr(lp_mod, "list_tables", lambda: ["supplemental_demand"])
    monkeypatch.setattr(
        lp_mod,
        "get_data",
        lambda table_name, columns=None, filters=None, query=None: (
            pd.DataFrame({"name": ["region", "time_index", "load_mw"]})
            if query is not None
            else supp
        ),
    )
    lc = _base_load_curves(n_hours=4)
    out = add_supplemental_demand(lc, model_year=2030, model_regions=["R1", "R2"])
    assert list(out["R1"]) == [150.0] * 4
    assert list(out["R2"]) == [100.0] * 4


def test_supp_wide_path_specific_wy_raises(monkeypatch):
    """The wide (user-supplied) path rejects weather-year-specific rows."""
    supp = pd.DataFrame(
        {
            "region": ["R1"],
            "time_index": ["all_hours"],
            "load_mw": [50.0],
            "weather_year": [2012],
        }
    )
    monkeypatch.setattr(lp_mod, "list_tables", lambda: ["supplemental_demand"])
    monkeypatch.setattr(
        lp_mod,
        "get_data",
        lambda table_name, columns=None, filters=None, query=None: (
            pd.DataFrame({"name": ["region", "time_index", "load_mw", "weather_year"]})
            if query is not None
            else supp
        ),
    )
    lc = _base_load_curves(n_hours=4)
    with pytest.raises(ValueError, match="does not support weather-year"):
        add_supplemental_demand(lc, model_year=2030, model_regions=["R1"])


# ---------------------------------------------------------------------------
# Interpolating demand for a planning year between years in the data
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "model_year, available, expected",
    [
        (2030, [2030, 2040], {2030: 1.0}),
        (2035, [2040, 2030], {2030: 0.5, 2040: 0.5}),
        (2032, [2025, 2030, 2040, 2050], {2030: 0.8, 2040: 0.2}),
        (2025, [2030, 2040], None),
        (2045, [2030, 2040], None),
        (2030, [], None),
    ],
)
def test_year_weights(model_year, available, expected):
    weights = lp_mod._year_weights(model_year, available)
    if expected is None:
        assert weights is None
    else:
        assert weights == pytest.approx(expected)


def _demand_by_year(year_loads, wy_hours, regions=("R1",)):
    """Long demand frame with a flat load per (year, region)."""
    frames = []
    for year, loads in year_loads.items():
        for region, load in zip(regions, loads):
            frames.append(
                _long_load(wy_hours, load, regions=(region,), model_year=year)
            )
    return pd.concat(frames, ignore_index=True)


@pytest.mark.parametrize("weather_year", [None, [2013, 2012]])
def test_make_load_curves_interpolates_between_years(monkeypatch, weather_year):
    """A model year between demand years is a linear blend of the two years."""
    demand = _demand_by_year(
        {2030: (100.0, 10.0), 2040: (200.0, 30.0), 2050: (1000.0, 1000.0)},
        {2012: 3, 2013: 3},
        regions=("R1", "R2"),
    )
    # Hour-varying demand so a mismatched hour alignment would show up.
    demand["load_mw"] += demand["time_index"]
    demand.loc[demand["weather_year"] == 2013, "load_mw"] += 5
    out = _run_make_load_curves(
        monkeypatch,
        demand,
        model_regions=("R1", "R2"),
        model_year=2034,
        weather_year=weather_year,
    )
    # 2034 is 40% of the way from 2030 to 2040; blocks match the chronological VRE order.
    assert list(out["R1"]) == pytest.approx([141.0, 142.0, 143.0, 146.0, 147.0, 148.0])
    assert list(out["R2"]) == pytest.approx([19.0, 20.0, 21.0, 24.0, 25.0, 26.0])


def test_make_load_curves_interpolates_aggregated_regions(monkeypatch):
    """Interpolated base regions are summed into their model region."""
    demand = _demand_by_year(
        {2030: (100.0, 10.0), 2040: (200.0, 30.0)},
        {2012: 2},
        regions=("p1", "p2"),
    )
    out = _run_make_load_curves(
        monkeypatch,
        demand,
        model_regions=("M1",),
        region_aggregations={"M1": ["p1", "p2"]},
        model_year=2035,
        weather_year=2012,
    )
    assert list(out["M1"]) == pytest.approx([170.0, 170.0])


def test_make_load_curves_exact_year_not_interpolated(monkeypatch):
    demand = _demand_by_year({2030: (100.0,), 2040: (200.0,)}, {2012: 2})
    out = _run_make_load_curves(monkeypatch, demand, model_year=2040)
    assert list(out["R1"]) == [200.0, 200.0]


@pytest.mark.parametrize("model_year, expected", [(2030, 110.0), (2035, 170.0)])
@pytest.mark.parametrize("weather_year", [None, 2012])
def test_make_load_curves_accepts_text_year_columns(
    monkeypatch, tmp_path, model_year, expected, weather_year
):
    demand = _demand_by_year({2030: (100.0,), 2040: (200.0,)}, {2012: 2}).astype(
        {"year": str, "weather_year": str}
    )
    demand.to_parquet(tmp_path / "demand.parquet", index=False)
    supplemental = pd.DataFrame(
        {
            "year": ["2030", "2040"],
            "weather_year": ["2012", "2012"],
            "region": ["R1", "R1"],
            "time_index": ["all", "all"],
            "load_mw": [10.0, 30.0],
        }
    )
    supplemental.to_parquet(tmp_path / "supplemental.parquet", index=False)
    settings = {
        "model_year": model_year,
        "model_regions": ["R1"],
        "demand_table": "demand.parquet",
        "supplemental_demand_table": "supplemental.parquet",
        "weather_year": weather_year,
    }
    monkeypatch.setattr(DataManager, "_instance", None)
    manager = DataManager()
    manager.initialize(settings, tmp_path)
    monkeypatch.setattr(lp_mod, "get_data", manager.get_data)
    monkeypatch.setattr(lp_mod, "list_tables", manager.list_tables)
    try:
        out = _make_load_curves(settings)
    finally:
        manager.close()
    assert list(out["R1"]) == [expected, expected]


@pytest.mark.parametrize("model_year", [2025, 2045])
def test_make_load_curves_year_outside_range_raises(monkeypatch, model_year):
    demand = _demand_by_year({2030: (100.0,), 2040: (200.0,)}, {2012: 2})
    with pytest.raises(ValueError, match="outside the range of years"):
        _run_make_load_curves(monkeypatch, demand, model_year=model_year)


def test_make_load_curves_interpolation_mismatched_hours_raises(monkeypatch):
    demand = pd.concat(
        [
            _long_load({2012: 3}, 100.0, model_year=2030),
            _long_load({2012: 2}, 200.0, model_year=2040),
        ],
        ignore_index=True,
    )
    with pytest.raises(ValueError, match="cannot be interpolated"):
        _run_make_load_curves(monkeypatch, demand, model_year=2035)


def test_make_load_curves_interpolation_missing_endpoint_raises(monkeypatch):
    demand = _demand_by_year({2030: (100.0,), 2040: (200.0,)}, {2012: 2})
    demand.loc[(demand["year"] == 2030) & (demand["time_index"] == 2), "load_mw"] = (
        np.nan
    )
    with pytest.raises(ValueError, match="do not have non-null demand in both years"):
        _run_make_load_curves(monkeypatch, demand, model_year=2035)


@pytest.mark.parametrize(
    "hi_weather_year, resolution",
    [(2012, "Set `weather_year`.*2012"), (2014, "Add at least one weather year")],
)
def test_make_load_curves_interpolation_requires_shared_weather_year_selection(
    monkeypatch, hi_weather_year, resolution
):
    demand = pd.concat(
        [
            _long_load({2012: 2, 2013: 2}, 100.0, model_year=2030),
            _long_load({hi_weather_year: 2}, 200.0, model_year=2040),
        ],
        ignore_index=True,
    )
    with pytest.raises(
        ValueError, match=f"matching weather-year coverage.*{resolution}"
    ):
        _run_make_load_curves(monkeypatch, demand, model_year=2035)


@pytest.mark.parametrize("extra_weather_year", [2013.0, "typo"])
def test_make_load_curves_interpolates_shared_weather_year_with_supplement(
    monkeypatch, extra_weather_year
):
    demand = pd.concat(
        [
            _long_load({2012: 2, 2013: 2}, 100.0, model_year=2030),
            _long_load({2012: 2}, 200.0, model_year=2040),
        ],
        ignore_index=True,
    )
    supp = pd.DataFrame(
        {
            "year": [2030, 2030, 2040],
            "weather_year": [2012, extra_weather_year, 2012],
            "region": ["R1"] * 3,
            "time_index": ["all"] * 3,
            "load_mw": [10.0, 1000.0, 30.0],
        }
    )
    options = dict(
        supp=supp,
        supp_cols=supp.columns.tolist(),
        model_year=2035,
        weather_year=2012,
    )
    if extra_weather_year == "typo":
        with pytest.raises(
            ValueError, match="supplemental demand row cites weather_year typo"
        ):
            _run_make_load_curves(monkeypatch, demand, **options)
    else:
        out = _run_make_load_curves(monkeypatch, demand, **options)
        assert list(out["R1"]) == pytest.approx([170.0, 170.0])


@pytest.mark.parametrize("weather_year", [None, [2012, "typo"]])
def test_make_load_curves_interpolation_invalid_weather_year_raises(
    monkeypatch, weather_year
):
    demand = _demand_by_year({2030: (100.0,), 2040: (200.0,)}, {"2012": 2, "typo": 2})
    with pytest.raises(ValueError, match="requires integer weather years.*typo"):
        _run_make_load_curves(
            monkeypatch, demand, model_year=2035, weather_year=weather_year
        )


def test_make_load_curves_interpolation_requested_weather_year_missing(monkeypatch):
    demand = pd.concat(
        [
            _long_load({2012: 2, 2013: 2}, 100.0, model_year=2030),
            _long_load({2012: 2}, 200.0, model_year=2040),
        ],
        ignore_index=True,
    )
    with pytest.raises(ValueError, match="for year 2040"):
        _run_make_load_curves(
            monkeypatch, demand, model_year=2035, weather_year=[2012, 2013]
        )


def test_make_load_curves_interpolates_supplemental_demand(monkeypatch):
    """Supplemental rows from the bracketing years are scaled by their weights."""
    demand = _demand_by_year({2030: (100.0,), 2040: (200.0,)}, {2012: 3})
    supp = pd.DataFrame(
        {
            "year": [2030, 2040, 2040],
            "region": ["R1", "R1", "R1"],
            "time_index": ["all", "all", 2],
            "load_mw": [10.0, 50.0, 20.0],
        }
    )
    out = _run_make_load_curves(
        monkeypatch,
        demand,
        supp=supp,
        supp_cols=["year", "region", "time_index", "load_mw"],
        model_year=2035,
    )
    # Base 150; supplemental 0.5 * 10 + 0.5 * 50 = 30, plus 0.5 * 20 in hour 2.
    assert list(out["R1"]) == pytest.approx([180.0, 190.0, 180.0])


def test_make_load_curves_supplemental_after_last_year_warns(monkeypatch, caplog):
    demand = _demand_by_year({2030: (100.0,), 2040: (200.0,)}, {2012: 2})
    supp = pd.DataFrame(
        {"year": [2030], "region": ["R1"], "time_index": ["all"], "load_mw": [10.0]}
    )
    with caplog.at_level("WARNING", logger="powergenome.load_profiles"):
        out = _run_make_load_curves(
            monkeypatch,
            demand,
            supp=supp,
            supp_cols=["year", "region", "time_index", "load_mw"],
            model_year=2035,
        )
    assert list(out["R1"]) == pytest.approx([150.0, 150.0])
    assert "ends in 2030" in caplog.text


# ── Demand response time index ──────────────────────────────────────────────


def _dr_settings():
    return {
        "input_folder": ".",
        "demand_response_fn": "dr.csv",
        "model_year": 2030,
        "flexible_demand_resources": {2030: {"ev": {}}},
        "demand_response": "s",
    }


def test_add_demand_response_keeps_time_index(monkeypatch):
    """Adding DR load must not renumber the 1-based time index."""
    dr = pd.DataFrame({"R1": [10.0, 0.0, 0.0, 0.0, 0.0, 0.0]})
    monkeypatch.setattr(lp_mod, "make_demand_response_profiles", lambda *a: dr)
    lc = _base_load_curves(n_hours=6, regions=("R1",))

    out = lp_mod.add_demand_response_resource_load(lc, _dr_settings())

    assert list(out.index) == [1, 2, 3, 4, 5, 6]
    assert out.index.name == "time_index"
    assert list(out["R1"]) == [110.0, 100.0, 100.0, 100.0, 100.0, 100.0]


def test_demand_response_then_supplemental_demand_alignment(monkeypatch):
    """Time-specific supplemental demand lands on the right hours after DR."""
    dr = pd.DataFrame({"R1": [10.0, 0.0, 0.0, 0.0, 0.0, 0.0]})
    supp = pd.DataFrame(
        {
            "region": ["R1", "R1", "R1"],
            "time_index": [1, 3, 6],
            "load_mw": [0.0, 30.0, 60.0],
        }
    )
    monkeypatch.setattr(lp_mod, "make_demand_response_profiles", lambda *a: dr)
    monkeypatch.setattr(lp_mod, "list_tables", lambda: ["supplemental_demand"])
    monkeypatch.setattr(
        lp_mod,
        "get_data",
        lambda table_name, columns=None, filters=None, query=None: (
            pd.DataFrame({"name": ["region", "time_index", "load_mw"]})
            if query is not None
            else supp
        ),
    )
    lc = _base_load_curves(n_hours=6, regions=("R1",))

    lc = lp_mod.add_demand_response_resource_load(lc, _dr_settings())
    out = add_supplemental_demand(lc, model_year=2030, model_regions=["R1"])

    assert list(out["R1"].values) == [110.0, 100.0, 130.0, 100.0, 100.0, 160.0]
