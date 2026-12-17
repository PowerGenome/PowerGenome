import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from powergenome.GenX import (
    DEFAULT_COLS,
    RESOURCE_COLUMNS,
    FolderStructure,
    GenXInputData,
    cap_retire_within_period,
    check_existing_storage_duration,
    check_retirement_budget,
    check_vre_profiles,
    create_multistage_df,
    create_policy_df,
    create_resource_df,
    filter_empty_columns,
    floor_retirement_requirements,
    process_genx_data,
    process_genx_data_old_format,
    round_col_values,
    set_must_run_generation,
    split_generators_data,
    update_newbuild_canretire,
)


# Tests setting the generation of a single must run resource to 1 in all hours.
def test_set_must_run_generation_single_tech():
    gen_variability = pd.DataFrame(
        {"gen_1": [0.5, 0.6, 0.7], "gen_2": [0.8, 0.9, 1.0], "gen_3": [0.0, 0.0, 0.0]}
    )
    must_run_techs = ["gen_3"]
    expected_output = pd.DataFrame(
        {"gen_1": [0.5, 0.6, 0.7], "gen_2": [0.8, 0.9, 1.0], "gen_3": [1.0, 1.0, 1.0]}
    )
    assert set_must_run_generation(gen_variability, must_run_techs).equals(
        expected_output
    )


# Tests setting the generation of multiple must run resources to 1 in all hours.
def test_set_must_run_generation_multiple_techs():
    gen_variability = pd.DataFrame(
        {"gen_1": [0.5, 0.6, 0.7], "gen_2": [0.8, 0.9, 1.0], "gen_3": [0.0, 0.0, 0.0]}
    )
    must_run_techs = ["gen_2", "gen_3"]
    expected_output = pd.DataFrame(
        {"gen_1": [0.5, 0.6, 0.7], "gen_2": [1.0, 1.0, 1.0], "gen_3": [1.0, 1.0, 1.0]}
    )
    assert set_must_run_generation(gen_variability, must_run_techs).equals(
        expected_output
    )


# Tests behavior when input dataframe is empty.
def test_set_must_run_generation_empty_dataframe():
    gen_variability = pd.DataFrame()
    must_run_techs = ["gen_3"]
    expected_output = pd.DataFrame()
    assert set_must_run_generation(gen_variability, must_run_techs).equals(
        expected_output
    )


# Tests behavior when list of must run techs is empty.
def test_set_must_run_generation_empty_tech_list():
    gen_variability = pd.DataFrame(
        {"gen_1": [0.5, 0.6, 0.7], "gen_2": [0.8, 0.9, 1.0], "gen_3": [0.0, 0.0, 0.0]}
    )
    must_run_techs = []
    expected_output = pd.DataFrame(
        {"gen_1": [0.5, 0.6, 0.7], "gen_2": [0.8, 0.9, 1.0], "gen_3": [0.0, 0.0, 0.0]}
    )
    assert set_must_run_generation(gen_variability, must_run_techs).equals(
        expected_output
    )


# Tests setting the generation of no must run resources to 1 in all hours.
def test_set_must_run_generation_no_techs():
    gen_variability = pd.DataFrame(
        {"gen_1": [0.5, 0.6, 0.7], "gen_2": [0.8, 0.9, 1.0], "gen_3": [0.0, 0.0, 0.0]}
    )
    expected_output = pd.DataFrame(
        {"gen_1": [0.5, 0.6, 0.7], "gen_2": [0.8, 0.9, 1.0], "gen_3": [0.0, 0.0, 0.0]}
    )
    assert set_must_run_generation(gen_variability).equals(expected_output)


# Tests that the function logs a warning message when trying to set a must run resource that is not found in the generation variability dataframe.
def test_set_must_run_generation_tech_not_found(caplog):
    import logging

    from pandas.testing import assert_frame_equal

    gen_variability = pd.DataFrame(
        {"gen_1": [0.5, 0.6, 0.7], "gen_2": [0.8, 0.9, 1.0], "gen_3": [0.0, 0.0, 0.0]}
    )
    must_run_techs = ["gen_4"]
    expected_output = pd.DataFrame(
        {"gen_1": [0.5, 0.6, 0.7], "gen_2": [0.8, 0.9, 1.0], "gen_3": [0.0, 0.0, 0.0]}
    )

    with caplog.at_level(logging.WARNING):
        assert_frame_equal(
            set_must_run_generation(gen_variability, must_run_techs), expected_output
        )
        assert "Trying to set gen_4 as a must run resource" in caplog.text


class TestCheckVreProfiles:

    # Given a dataframe of generators with a "Resource" column and a dataframe of hourly generation for each resource, when all VRE resources have variable generation profiles, then no warning is issued.
    def test_all_vre_variable_profiles(self, caplog):
        gen_df = pd.DataFrame({"Resource": ["VRE1", "VRE2", "VRE3"], "VRE": [1, 1, 1]})
        gen_var_df = pd.DataFrame(
            {"VRE1": [0, 1, 0], "VRE2": [1, 0, 1], "VRE3": [0, 1, 0]}
        )

        with caplog.at_level(logging.WARNING):
            check_vre_profiles(gen_df, gen_var_df)

        assert len(caplog.records) == 0

    # Given an empty dataframe of generators and an empty dataframe of hourly generation for each resource, then no warning is issued.
    def test_empty_dataframes(self, caplog):
        gen_df = pd.DataFrame(columns=["Resource"])
        gen_var_df = pd.DataFrame()

        with caplog.at_level(logging.WARNING):
            check_vre_profiles(gen_df, gen_var_df)

        assert len(caplog.records) == 0

    # Given a dataframe of generators with a "Resource" column and a dataframe of hourly generation for each resource, when all VRE resources have variable generation profiles, then no warning should be issued.
    def test_non_variable_vre_profiles_warning(self, caplog):
        gen_df = pd.DataFrame({"Resource": ["VRE1", "VRE2", "VRE3"], "VRE": [1, 1, 1]})
        gen_var_df = pd.DataFrame(
            {"VRE1": [0, 1, 0], "VRE2": [1, 1, 1], "VRE3": [0, 1, 0]}
        )

        with caplog.at_level(logging.WARNING):
            check_vre_profiles(gen_df, gen_var_df)

        assert len(caplog.records) == 1
        assert (
            "The variable resources ['VRE2'] have non-variable generation profiles."
            in caplog.records[0].message
        )

    def test_custom_vre_column(self, caplog):
        gen_df = pd.DataFrame(
            {
                "Resource": ["VRE1", "VRE2", "VRE3"],
                "VRE": [0, 1, 0],
                "VRE_STOR": [1, 0, 1],
            }
        )
        gen_var_df = pd.DataFrame(
            {"VRE1": [0, 1, 0], "VRE2": [1, 1, 1], "VRE3": [0, 1, 0]}
        )

        with caplog.at_level(logging.WARNING):
            check_vre_profiles(gen_df, gen_var_df, vre_cols=["VRE", "VRE_STOR"])

        assert len(caplog.records) == 1
        assert (
            "The variable resources ['VRE2'] have non-variable generation profiles."
            in caplog.records[0].message
        )


def test_update_newbuild_canretire():
    """Test the update_newbuild_canretire function."""
    # Test case 1: Default behaviour
    input_df = pd.DataFrame({"New_Build": [1, -1, 0, 1], "Other_Column": [1, 2, 3, 4]})
    expected_df = pd.DataFrame(
        {
            "New_Build": [1, 0, 0, 1],
            "Other_Column": [1, 2, 3, 4],
            "Can_Retire": [1, 0, 1, 1],
        }
    )
    result_df = update_newbuild_canretire(input_df)
    pd.testing.assert_frame_equal(result_df, expected_df)

    # Test case 2: Missing New_Build column
    input_df = pd.DataFrame({"Other_Column": [1, 2, 3]})
    result_df = update_newbuild_canretire(input_df)
    pd.testing.assert_frame_equal(result_df, input_df)

    # Test case 3: Empty DataFrame
    input_df = pd.DataFrame(
        {
            "New_Build": pd.Series([], dtype=int),
            "Other_Column": pd.Series([], dtype=int),
        }
    )
    expected_df = pd.DataFrame(
        {
            "New_Build": pd.Series([], dtype=int),
            "Other_Column": pd.Series([], dtype=int),
            "Can_Retire": pd.Series([], dtype=int),
        }
    )
    result_df = update_newbuild_canretire(input_df)
    pd.testing.assert_frame_equal(result_df, expected_df)

    # Test case 4: DataFrame with NaN values
    input_df = pd.DataFrame(
        {"New_Build": [1, np.nan, -1, 0], "Other_Column": [1, 2, 3, 4]}
    )
    expected_df = pd.DataFrame(
        {"New_Build": [1, np.nan, -1, 0], "Other_Column": [1, 2, 3, 4]}
    )
    result_df = update_newbuild_canretire(input_df)
    pd.testing.assert_frame_equal(result_df, expected_df)


def test_filter_empty_columns():
    """Test filter_empty_columns function with various test cases."""
    # Test case 1: Default behaviour
    df_basic = pd.DataFrame(
        {
            "valid_col": [1, 2, 3],
            "zero_col": [0, 0, 0],
            "none_col": [None, None, None],
            "string_no_fuel_col": ["No_fuel", "No_fuel", "No_fuel"],
            "mixed_col": [1, None, "No_fuel"],
            "valid_string": ["a", "b", "c"],
        }
    )
    result = filter_empty_columns(df_basic)
    assert sorted(result) == sorted(
        ["valid_col", "mixed_col", "valid_string"]
    ), "Basic case failed"

    # Test case 2: Empty DataFrame
    df_empty = pd.DataFrame({})
    assert filter_empty_columns(df_empty) == [], "Empty DataFrame case failed"

    # Test case 3: All invalid columns
    df_invalid = pd.DataFrame(
        {
            "zero_col": [0, 0],
            "none_col": [None, None],
            "string_no_fuel_col": ["No_fuel", "No_fuel"],
        }
    )
    assert filter_empty_columns(df_invalid) == [], "All invalid columns case failed"

    # Test case 4: Mixed types
    df_mixed = pd.DataFrame(
        {
            "mixed_types": [1, "text", 3.14],
            "mixed_invalid": [0, None, "None"],  # For now, mixed types are allowed
            "bool_col": [True, False, True],
        }
    )
    assert sorted(filter_empty_columns(df_mixed)) == sorted(
        ["mixed_types", "mixed_invalid", "bool_col"]
    ), "Mixed types case failed"

    # Test case 5: Edge cases
    df_edge = pd.DataFrame(
        {
            "empty_str": ["", "", ""],
            "whitespace": [" ", "  ", "\t"],
            "zero_float": [0.0, 0.0, 0.0],
            "valid_zero_one": [0, 1, 0],
        }
    )
    assert sorted(filter_empty_columns(df_edge)) == sorted(
        ["whitespace", "valid_zero_one"]
    ), "Edge cases failed"

    # Test case 6: NaN values
    df_nan = pd.DataFrame(
        {
            "nan_col": [np.nan, np.nan, np.nan],
            "mixed_nan": [1, np.nan, 3],
            "inf_col": [np.inf, -np.inf, np.inf],
        }
    )
    assert sorted(filter_empty_columns(df_nan)) == sorted(
        ["mixed_nan", "inf_col"]
    ), "NaN values case failed"


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize(
    "dtype", [None, object, "string", "string[pyarrow]", "category"]
)
def test_filter_empty_columns_missing_strings(dtype):
    df = pd.DataFrame(
        {
            "valid": pd.Series(["metadata", None], dtype=dtype),
            "empty": pd.Series(["", None], dtype=dtype),
            "missing": pd.Series([None, None], dtype=dtype),
        }
    )
    original = df.copy(deep=True)

    assert filter_empty_columns(df) == ["valid"]
    pd.testing.assert_frame_equal(df, original)


@pytest.mark.parametrize("dtype", ["Int64", "Float64", "boolean", "int64[pyarrow]"])
def test_filter_empty_columns_nullable_numeric_and_boolean(dtype):
    df = pd.DataFrame(
        {
            "valid": pd.Series([1, None], dtype=dtype),
            "zero": pd.Series([0, None], dtype=dtype),
            "missing": pd.Series([None, None], dtype=dtype),
        }
    )

    assert filter_empty_columns(df) == ["valid"]


@pytest.mark.parametrize("dtype", [object, "string", "boolean", "Int64", "category"])
def test_filter_empty_columns_zero_rows(dtype):
    df = pd.DataFrame({"empty": pd.Series(dtype=dtype)})

    assert filter_empty_columns(df) == []


def test_filter_empty_columns_preserves_explicit_nullable_fuel_strings():
    df = pd.DataFrame(
        {
            "plain_fuel": ["No_fuel", None],
            "object_fuel": pd.Series(["No_fuel", None], dtype=object),
            "Fuel": pd.Series(["No_fuel", None], dtype="string"),
        }
    )

    assert filter_empty_columns(df) == ["Fuel"]


def test_create_resource_df_missing_optional_metadata():
    df = pd.DataFrame(
        {
            "Resource": ["wind_1", "wind_2"],
            "VRE": [1, 1],
            "metadata": ["available", None],
            "empty_metadata": ["", None],
        }
    )

    result = create_resource_df(df, "VRE")

    assert result["Resource"].tolist() == ["wind_1", "wind_2"]
    assert "metadata" in result.columns
    assert "empty_metadata" not in result.columns
    assert pd.isna(result.loc[1, "metadata"])


def test_filter_empty_columns_errors():
    """Test error handling in filter_empty_columns."""
    # Test with non-DataFrame input
    with pytest.raises(AttributeError):
        filter_empty_columns([1, 2, 3])


@pytest.fixture
def sample_gen_data():
    """Create sample generator data for testing."""
    return pd.DataFrame(
        {
            # Default columns
            "Resource": [
                "therm_nc",
                "stor_sym",
                "therm_uc",
                "stor_asym",
                "must_run_1",
                "flex_1",
                "vre_1",
                "hydro_1",
                "vre_2",
            ],
            "Zone": [1, 2, 1, 3, 4, 5, 6, 2, 2],
            "New_Build": [1, 0, 1, 0, 0, 1, 1, 1, 1],
            "Can_Retire": [1, 1, 1, 1, 0, 1, 0, 1, 1],
            # Resource tag columns
            "THERM": [1, 0, 2, 0, 0, 0, 0, 0, 0],
            "STOR": [0, 1, 0, 2, 0, 0, 0, 0, 0],
            "VRE": [0, 0, 0, 0, 0, 0, 1, 0, 1],
            "MUST_RUN": [0, 0, 0, 0, 1, 0, 0, 0, 0],
            "FLEX": [0, 0, 0, 0, 0, 1, 0, 0, 0],
            "HYDRO": [0, 0, 0, 0, 0, 0, 0, 1, 0],
            # Resource specific columns
            "Existing_Cap_MW": [100, 200, 300, 400, 500, 600, 700, 800, 900],
            "Min_Power": [0.4, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],  # THERM column
            "Down_Time": [6.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # THERM column
            "Up_Time": [6.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # THERM column
            "Eff_Down": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # HYDRO column
            "Eff_Up": [0.0, 0.8, 0.0, 0.7, 0.0, 0.0, 0.0, 1.0, 0.0],  # STOR column
            "Max_Cap_MWh": [0.0, 200, 0.0, 100, 0.0, 0.0, 0.0, 0.0, 0.0],  # STOR column
            "LDS": [0, 1, 0, 1, 0, 0, 0, 1, 0],  # HYDRO and STOR column
            "Num_VRE_Bins": [0, 0, 0, 0, 0, 0, 1, 0, 1],  # VRE column
            "Ramp_Up_Percentage": [
                0.1,
                0.0,
                0.2,
                0.0,
                0.0,
                0.0,
                0.0,
                0.8,
                0.0,
            ],  # THERM column
            "Ramp_Dn_Percentage": [
                0.3,
                0.0,
                0.5,
                0.0,
                0.0,
                0.0,
                0.0,
                0.7,
                0.0,
            ],  # THERM column
            "Flexible_Demand_Energy_Eff": [
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.9,
                0.0,
                0.0,
                0.0,
            ],  # FLEX column
            "Max_Flexible_Demand_Advance": [
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.3,
                0.0,
                0.0,
                0.0,
            ],  # FLEX column
            "Max_Flexible_Demand_Delay": [
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.3,
                0.0,
                0.0,
                0.0,
            ],  # FLEX column
            "Var_OM_Cost_per_MWh_In": [
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                100,
                0.0,
                0.0,
                0.0,
            ],  # FLEX column
            "Hydro_Energy_to_Power_Ratio": [
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.8,
                0.0,
            ],  # HYDRO column
            # Policy columns
            "ESR_1": [1, 0, 1, 0, 0, 1, 0, 0, 0],
            "ESR_2": [0, 1, 1, 0, 0, 0, 1, 0, 0],
            "CapRes_1": [0.5, 0.0, 0.7, 0.1, 0, 0.5, 0, 0, 0],
            "CapRes_2": [0.0, 0.5, 0.0, 0.3, 0, 0.0, 0, 0, 0],
            "MinCapTag_1": [1, 0, 1, 0, 0, 0, 0, 0, 0],
            "MinCapTag_2": [0, 1, 1, 0, 0, 1, 0, 0, 0],
            "MaxCapTag_1": [1, 0, 1, 0, 0, 0, 1, 0, 1],
            "MaxCapTag_2": [0, 1, 1, 0, 0, 1, 0, 0, 1],
            # Multi-stage columns
            "WACC": [0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05],
            "Capital_Recovery_Period": [1, 2, 3, 4, 5, 6, 7, 8, 9],
            "Lifetime": [10, 10, 20, 20, 30, 30, 40, 40, 50],
            # R_ID
            "R_ID": [1, 2, 3, 4, 5, 6, 7, 8, 9],
            # Other columns
            "Extra_Col": [1, 2, 3, 4, 5, 6, 7, 8, 9],
        }
    )


def test_create_resource_df(sample_gen_data):
    """Test create_resource_df function with various test cases."""

    input_df = sample_gen_data

    # Test case 1: THERM resource
    therm_result = create_resource_df(input_df, "THERM")
    assert (
        list(therm_result.columns[:5]) == DEFAULT_COLS
    ), "Default columns should be first"
    assert "Model" in therm_result.columns, "THERM should be renamed to Model"
    assert therm_result["Model"].tolist() == [
        1,
        2,
    ]  # Check that the Model column is correct
    assert "Eff_Up" not in therm_result.columns, "STOR columns should be removed"
    assert len(therm_result) == 2, "Should only include rows where THERM > 0"
    assert all(
        col in therm_result.columns for col in RESOURCE_COLUMNS["THERM"]
    ), "All THERM specific columns should be present"

    # Test case 2: STOR resource
    stor_result = create_resource_df(input_df, "STOR")
    assert (
        list(stor_result.columns[:5]) == DEFAULT_COLS
    ), "Default columns should be first"
    assert "Model" in stor_result.columns, "STOR should be renamed to Model"
    assert stor_result["Model"].tolist() == [
        1,
        2,
    ]  # Check that the Model column is correct
    assert "Min_Power" not in stor_result.columns, "THERM columns should be removed"
    assert stor_result["LDS"].tolist() == [1, 1]  # Check that the LDS column is correct
    assert len(stor_result) == 2, "Should only include rows where STOR > 0"

    # Test case 3: VRE resource
    vre_result = create_resource_df(input_df, "VRE")
    assert (
        list(vre_result.columns[:5]) == DEFAULT_COLS
    ), "Default columns should be first"
    assert "Model" not in vre_result.columns, "VRE should not be renamed to Model"
    assert "Min_Power" not in vre_result.columns, "THERM columns should be removed"
    assert len(vre_result) == 2, "Should only include rows where VRE=1"
    assert all(
        col in vre_result.columns for col in RESOURCE_COLUMNS["VRE"]
    ), "All VRE specific columns should be present"

    # Test case 4: MUST_RUN resource
    must_run_result = create_resource_df(input_df, "MUST_RUN")
    assert (
        list(must_run_result.columns[:5]) == DEFAULT_COLS
    ), "Default columns should be first"
    assert (
        "Model" not in must_run_result.columns
    ), "MUST_RUN should not be renamed to Model"
    assert "Min_Power" not in must_run_result.columns, "THERM columns should be removed"
    assert len(must_run_result) == 1, "Should only include rows where MUST_RUN=1"
    assert all(
        col in must_run_result.columns for col in RESOURCE_COLUMNS["MUST_RUN"]
    ), "All MUST_RUN specific columns should be present"

    # Test case 5: FLEX resource
    flex_result = create_resource_df(input_df, "FLEX")
    assert (
        list(flex_result.columns[:5]) == DEFAULT_COLS
    ), "Default columns should be first"
    assert "Model" not in flex_result.columns, "FLEX should not be renamed to Model"
    assert "Min_Power" not in flex_result.columns, "THERM columns should be removed"
    assert len(flex_result) == 1, "Should only include rows where FLEX=1"
    assert all(
        col in flex_result.columns for col in RESOURCE_COLUMNS["FLEX"]
    ), "All FLEX specific columns should be present"

    # Test case 6: HYDRO resource
    hydro_result = create_resource_df(input_df, "HYDRO")
    assert (
        list(hydro_result.columns[:5]) == DEFAULT_COLS
    ), "Default columns should be first"
    assert "Model" not in hydro_result.columns, "HYDRO should not be renamed to Model"
    assert "Min_Power" in hydro_result.columns, "THERM columns should be removed"
    assert len(hydro_result) == 1, "Should only include rows where HYDRO=1"
    assert hydro_result["LDS"].tolist() == [1]  # Check that the LDS column is correct

    # Test case 7: Invalid resource tag
    invalid_result = create_resource_df(input_df, "INVALID")
    assert (
        invalid_result.empty
    ), "Should return empty DataFrame for invalid resource tag"

    # Test case 8: Empty DataFrame
    empty_result = create_resource_df(pd.DataFrame(), "THERM")
    assert empty_result.empty, "Should return empty DataFrame for empty input"

    # Test case 9: Missing required columns
    incomplete_df = pd.DataFrame({"THERM": [1, 0, 1], "Extra_Col": [1, 2, 3]})
    incomplete_result = create_resource_df(incomplete_df, "THERM")
    assert set(DEFAULT_COLS) - set(
        incomplete_result.columns
    ), "Should warn about missing required columns"


def test_create_resource_df_all_zero_columns():
    """Test handling of columns with all zero values."""
    input_df = pd.DataFrame(
        {
            "Resource": ["therm_1", "therm_2"],
            "Zone": [1, 2],
            "New_Build": [1, 0],
            "THERM": [1, 1],
            "Min_Power": [0, 0],  # All zeros
            "Eff_Up": [0, 0],  # All zeros but not THERM column
            "Ramp_Up_Percentage": [0.1, 0.2],
        }
    )

    result = create_resource_df(input_df, "THERM")
    assert "Ramp_Up_Percentage" in result.columns, "Should keep non-zero columns"
    assert (
        "Min_Power" in result.columns
    ), "Should remove all-zero columns unless in DEFAULT_COLS or THERM column"
    assert (
        "Eff_Up" not in result.columns
    ), "Should remove all-zero columns unless in THERM column or DEFAULT_COLS"


def test_create_resource_df_none_values():
    """Test handling of None values."""
    input_df = pd.DataFrame(
        {
            "Resource": ["therm_1", "therm_2"],
            "Zone": [1, 2],
            "New_Build": [1, 0],
            "THERM": [1, 1],
            "Min_Power": [None, None],  # All None
            "Eff_Up": [None, None],  # All None but not THERM column
            "Ramp_Up_Percentage": [0.1, None],  # Mixed None
        }
    )

    result = create_resource_df(input_df, "THERM")
    assert (
        "Ramp_Up_Percentage" in result.columns
    ), "Should keep columns with some valid values"
    assert (
        "Min_Power" in result.columns
    ), "Should not remove columns with all None values because it's a required column"
    assert "Eff_Up" not in result.columns, "Should remove columns with all None values"


def test_create_resource_df_column_order():
    """Test that column order is correct."""
    input_df = pd.DataFrame(
        {
            "Extra_First": [1, 2],
            "Resource": ["therm_1", "therm_2"],
            "Zone": [1, 2],
            "New_Build": [1, 0],
            "Can_Retire": [1, 1],
            "Existing_Cap_MW": [100, 200],
            "THERM": [1, 1],
            "Extra_Last": [3, 4],
        }
    )

    result = create_resource_df(input_df, "THERM")
    assert list(result.columns)[: len(DEFAULT_COLS)] == [
        col for col in DEFAULT_COLS if col in result.columns
    ], "Default columns should be first and in correct order"


def test_create_policy_df():
    """Test create_policy_df function with various test cases."""
    # Mock data
    input_df = pd.DataFrame(
        {
            "Resource": ["gen_1", "gen_2", "gen_3", "gen_4"],
            "Zone": [1, 2, 3, 4],
            "New_Build": [1, 0, 1, 0],
            "Can_Retire": [1, 1, 1, 1],
            "ESR_1": [1, 0, 1, 0],
            "ESR_2": [0, 1, 1, 0],
            "CapRes_1": [0.5, 0, 0.7, 0],
            "CapRes_2": [0, 0.5, 0, 0.3],
            "MinCapTag_1": [1, 0, 0, 1],
            "MinCapTag_2": [0, 1, 0, 0],
            "MaxCapTag_1": [1, 0, 1, 0],
            "MaxCapTag_2": [0, 1, 0, 1],
            "Other_Col": [1, 2, 3, 4],
        }
    )

    # Test case 1: ESR policy
    esr_policy = {"oldtag": "ESR_", "newtag": "ESR_"}
    esr_result = create_policy_df(input_df.copy(), esr_policy)

    assert list(esr_result.columns) == [
        "Resource",
        "ESR_1",
        "ESR_2",
    ], "Should only include Resource and ESR columns"
    assert len(esr_result) == 3, "Should only include rows with non-zero ESR values"
    assert not any(
        col.startswith("CapRes_") for col in esr_result.columns
    ), "Should not include other policy columns"

    # Test case 2: Capacity reserve policy with tag renaming
    cap_res_policy = {"oldtag": "CapRes_", "newtag": "Derating_factor_"}
    cap_res_result = create_policy_df(input_df.copy(), cap_res_policy)

    assert (
        "Derating_factor_1" in cap_res_result.columns
    ), "Should rename CapRes_ to Derating_factor_"
    assert (
        "Derating_factor_2" in cap_res_result.columns
    ), "Should rename CapRes_ to Derating_factor_"
    assert (
        len(cap_res_result) == 4
    ), "Should only include rows with non-zero CapRes values"
    assert not any(
        col.startswith("ESR_") for col in cap_res_result.columns
    ), "Should not include other policy columns"
    assert not any(
        col.startswith("MinCapTag_") for col in cap_res_result.columns
    ), "Should not include other policy columns"
    assert not any(
        col.startswith("MaxCapTag_") for col in cap_res_result.columns
    ), "Should not include other policy columns"
    assert cap_res_result["Derating_factor_1"].tolist() == [
        0.5,
        0.0,
        0.7,
        0.0,
    ], "Should include the correct values"
    assert cap_res_result["Derating_factor_2"].tolist() == [
        0.0,
        0.5,
        0.0,
        0.3,
    ], "Should include the correct values"

    # Test case 3: Min capacity policy with tag renaming
    min_cap_policy = {"oldtag": "MinCapTag_", "newtag": "Min_Cap_"}
    min_cap_result = create_policy_df(input_df.copy(), min_cap_policy)

    assert "Min_Cap_1" in min_cap_result.columns, "Should rename MinCapTag_ to Min_Cap_"
    assert "Min_Cap_2" in min_cap_result.columns, "Should rename MinCapTag_ to Min_Cap_"
    assert (
        len(min_cap_result) == 3
    ), "Should only include rows with non-zero MinCapTag values"
    assert not any(
        col.startswith("CapRes_") for col in min_cap_result.columns
    ), "Should not include other policy columns"
    assert min_cap_result["Min_Cap_1"].tolist() == [
        1,
        0,
        1,
    ], "Should include the correct values"
    assert min_cap_result["Min_Cap_2"].tolist() == [
        0,
        1,
        0,
    ], "Should include the correct values"

    # Test case 4: Max capacity policy with tag renaming
    max_cap_policy = {"oldtag": "MaxCapTag_", "newtag": "Max_Cap_"}
    max_cap_result = create_policy_df(input_df.copy(), max_cap_policy)

    assert "Max_Cap_1" in max_cap_result.columns, "Should rename MaxCapTag_ to Max_Cap_"
    assert "Max_Cap_2" in max_cap_result.columns, "Should rename MaxCapTag_ to Max_Cap_"
    assert (
        len(max_cap_result) == 4
    ), "Should only include rows with non-zero MaxCapTag values"
    assert not any(
        col.startswith("CapRes_") for col in max_cap_result.columns
    ), "Should not include other policy columns"
    assert max_cap_result["Max_Cap_1"].tolist() == [
        1,
        0,
        1,
        0,
    ], "Should include the correct values"
    assert max_cap_result["Max_Cap_2"].tolist() == [
        0,
        1,
        0,
        1,
    ], "Should include the correct values"

    # Test case 5: Policy tag not present
    missing_policy = {"oldtag": "Missing_", "newtag": "New_"}
    missing_result = create_policy_df(input_df.copy(), missing_policy)

    assert (
        missing_result.empty
    ), "Should return empty DataFrame when policy tag not found"

    # Test case 6: All zero values
    zero_df = pd.DataFrame(
        {"Resource": ["gen_1", "gen_2"], "ESR_1": [0, 0], "ESR_2": [0, 0]}
    )
    zero_result = create_policy_df(zero_df.copy(), esr_policy)

    assert (
        zero_result.empty
    ), "Should return empty DataFrame when all policy values are zero"


def test_create_policy_df_edge_cases():
    """Test create_policy_df with edge cases."""
    # Test case 1: Empty DataFrame
    empty_df = pd.DataFrame()
    policy_info = {"oldtag": "ESR_", "newtag": "ESR_"}
    empty_result = create_policy_df(empty_df, policy_info)

    assert empty_result.empty, "Should handle empty DataFrame"

    # Test case 2: Missing Resource column
    no_resource_df = pd.DataFrame({"ESR_1": [1, 0], "ESR_2": [0, 1]})
    with pytest.raises(KeyError):
        create_policy_df(no_resource_df.copy(), policy_info)

    # Test case 3: Mixed data types
    mixed_df = pd.DataFrame(
        {"Resource": ["gen_1", "gen_2"], "ESR_1": [1, "high"], "ESR_2": [0.5, True]}
    )
    with pytest.raises(ValueError):
        create_policy_df(mixed_df.copy(), policy_info)


def test_create_policy_df_valid_values():
    """Test that valid values pass validation."""
    # Valid ESR values
    valid_esr_df = pd.DataFrame(
        {"Resource": ["gen_1", "gen_2"], "ESR_1": [0, 1], "ESR_2": [1, 0]}
    )
    esr_policy = {"oldtag": "ESR_", "newtag": "ESR_"}
    result = create_policy_df(valid_esr_df, esr_policy)
    assert not result.empty, "Should accept valid ESR values (0 and 1)"

    # Fractional ESR values give partial credit in GenX and pass through unchanged
    fractional_esr_df = pd.DataFrame(
        {
            "Resource": ["gen_1", "gen_2", "gen_3"],
            "ESR_1": [0.4, 1.0, 0.0],
            "ESR_2": [0.12, 0.0, 0.0],
        }
    )
    result = create_policy_df(fractional_esr_df, esr_policy)
    assert list(result["Resource"]) == ["gen_1", "gen_2"]
    assert list(result["ESR_1"]) == [0.4, 1.0]
    assert list(result["ESR_2"]) == [0.12, 0.0]

    # Valid CapRes values
    valid_cap_res_df = pd.DataFrame(
        {
            "Resource": ["gen_1", "gen_2"],
            "CapRes_1": [0.5, 1.0],
            "CapRes_2": [0.0, 0.75],
        }
    )
    cap_res_policy = {"oldtag": "CapRes_", "newtag": "CapRes_"}
    result = create_policy_df(valid_cap_res_df, cap_res_policy)
    assert not result.empty, "Should accept valid CapRes values (between 0 and 1)"

    # Valid mixed policy types
    valid_mixed_df = pd.DataFrame(
        {
            "Resource": ["gen_1", "gen_2"],
            "ESR_1": [0, 1],
            "MinCapTag_1": [1, 0],
            "MaxCapTag_1": [1, 1],
            "CapRes_1": [0.5, 0.75],
        }
    )
    # Test each policy type separately
    for policy_type in ["ESR_", "MinCapTag_", "MaxCapTag_", "CapRes_"]:
        policy_info = {"oldtag": policy_type, "newtag": policy_type}
        result = create_policy_df(valid_mixed_df.copy(), policy_info)
        assert not result.empty, f"Should accept valid {policy_type} values"


def test_create_policy_df_object_dtype_policy_columns():
    """Policy columns are object dtype in generator data (see add_resource_tags).

    pandas 3 no longer downcasts all-numeric object columns when missing values
    are filled, so these columns must be selected by name rather than by numeric
    dtype. Otherwise the policy assignment files are silently skipped and the
    policy columns stay in the resource files.
    """
    input_df = pd.DataFrame(
        {
            "Resource": ["gen_1", "gen_2", "gen_3"],
            "ESR_1": pd.Series([1, 0, 0], dtype=object),
            "CapRes_1": pd.Series([0.0, 0.25, 0.0], dtype=object),
        }
    )

    esr_result = create_policy_df(input_df.copy(), {"oldtag": "ESR_", "newtag": "ESR_"})
    assert list(esr_result.columns) == ["Resource", "ESR_1"]
    assert list(esr_result["Resource"]) == ["gen_1"]

    cap_res_df = input_df.copy()
    cap_res_result = create_policy_df(
        cap_res_df, {"oldtag": "CapRes_", "newtag": "Derating_factor_"}
    )
    assert list(cap_res_result["Resource"]) == ["gen_2"]
    assert "Derating_factor_1" in cap_res_result.columns
    assert "CapRes_1" not in cap_res_df.columns, "Policy columns are removed from df"


def test_create_policy_df_invalid_values():
    """Test value validation rules for different policy types."""
    # Test ESR_ validation (must be between 0 and 1)
    esr_policy = {"oldtag": "ESR_", "newtag": "ESR_"}
    for bad_value in [1.5, -0.1]:
        invalid_esr_df = pd.DataFrame(
            {
                "Resource": ["gen_1", "gen_2"],
                "ESR_1": [bad_value, 1],
                "ESR_2": [0, 1],
            }
        )
        with pytest.raises(ValueError, match="can only have values between 0 and 1"):
            create_policy_df(invalid_esr_df, esr_policy)

    # MinCapTag_ stays binary even though ESR_ accepts fractions
    fractional_min_cap_df = pd.DataFrame(
        {"Resource": ["gen_1", "gen_2"], "MinCapTag_1": [0.5, 1]}
    )
    with pytest.raises(ValueError, match="can only have values 0 or 1"):
        create_policy_df(
            fractional_min_cap_df, {"oldtag": "MinCapTag_", "newtag": "Min_Cap_"}
        )

    # Test MinCapTag_ validation (must be 0 or 1)
    invalid_min_cap_df = pd.DataFrame(
        {
            "Resource": ["gen_1", "gen_2"],
            "MinCapTag_1": [2, 1],  # 2 is invalid
            "MinCapTag_2": [0, 1],
        }
    )
    min_cap_policy = {"oldtag": "MinCapTag_", "newtag": "Min_Cap_"}
    with pytest.raises(ValueError, match="can only have values 0 or 1"):
        create_policy_df(invalid_min_cap_df, min_cap_policy)

    # Test MaxCapTag_ validation (must be 0 or 1)
    invalid_max_cap_df = pd.DataFrame(
        {
            "Resource": ["gen_1", "gen_2"],
            "MaxCapTag_1": [-1, 1],  # -1 is invalid
            "MaxCapTag_2": [0, 1],
        }
    )
    max_cap_policy = {"oldtag": "MaxCapTag_", "newtag": "Max_Cap_"}
    with pytest.raises(ValueError, match="can only have values 0 or 1"):
        create_policy_df(invalid_max_cap_df, max_cap_policy)

    # Test CapRes_ validation (must be between 0 and 1)
    invalid_cap_res_df = pd.DataFrame(
        {
            "Resource": ["gen_1", "gen_2"],
            "CapRes_1": [1.5, 0.5],  # 1.5 is invalid
            "CapRes_2": [0.3, 0.7],
        }
    )
    cap_res_policy = {"oldtag": "CapRes_", "newtag": "Derating_factor_"}
    with pytest.raises(ValueError):
        create_policy_df(invalid_cap_res_df, cap_res_policy)


def test_create_policy_df_inplace_modification():
    """Test that original DataFrame is modified correctly."""
    input_df = pd.DataFrame(
        {
            "Resource": ["gen_1", "gen_2"],
            "ESR_1": [1, 0],
            "ESR_2": [0, 1],
            "Other_Col": [1, 2],
        }
    )

    policy_info = {"oldtag": "ESR_", "newtag": "ESR_"}
    _ = create_policy_df(input_df, policy_info)

    assert not any(
        col.startswith("ESR_") for col in input_df.columns
    ), "Policy columns should be removed from original DataFrame"
    assert (
        "Other_Col" in input_df.columns
    ), "Non-policy columns should remain in original DataFrame"
    assert (
        "Resource" in input_df.columns
    ), "Resource column should remain in original DataFrame"


def test_create_policy_df_column_values():
    """Test that policy values are preserved correctly."""
    # Mock data
    input_df = pd.DataFrame(
        {
            "Resource": ["gen_1", "gen_2", "gen_3"],
            "ESR_1": [1, 0, 1],
            "ESR_2": [0, 1, 1],
            "Other_Col": [1, 2, 3],
        }
    )

    policy_info = {"oldtag": "ESR_", "newtag": "New_ESR_"}
    result = create_policy_df(input_df.copy(), policy_info)

    assert (
        result["New_ESR_1"] == [1, 0, 1]
    ).all(), "Values should be preserved after renaming"
    assert (
        result["New_ESR_2"] == [0, 1, 1]
    ).all(), "Values should be preserved after filtering zeros"
    assert "Other_Col" not in result.columns, "Non-policy columns should be removed"


def test_create_multistage_df_basic():
    """Test basic functionality of create_multistage_df."""
    # Mock data
    input_df = pd.DataFrame(
        {
            "Resource": ["gen_1", "gen_2"],
            "WACC": [100, 200],
            "Capital_Recovery_Period": [150, 250],
            "Lifetime": [1, 2],
            "Min_Retired_Cap_MW": [1, 2],
            "Min_Retired_Energy_Cap_MW": [1, 2],
            "Min_Retired_Charge_Cap_MW": [1, 2],
            "Other_Col": [1, 2],
        }
    )

    multistage_cols = [
        "WACC",
        "Capital_Recovery_Period",
        "Lifetime",
        "Min_Retired_Cap_MW",
        "Min_Retired_Energy_Cap_MW",
        "Min_Retired_Charge_Cap_MW",
    ]

    # Get result and verify
    result = create_multistage_df(input_df.copy(), multistage_cols)

    assert list(result.columns) == [
        "Resource",
        "WACC",
        "Capital_Recovery_Period",
        "Lifetime",
        "Min_Retired_Cap_MW",
        "Min_Retired_Energy_Cap_MW",
        "Min_Retired_Charge_Cap_MW",
    ], "Result should contain Resource and multistage columns"
    assert len(result) == 2, "Should preserve all rows"
    assert (result["WACC"] == [100, 200]).all(), "Should preserve WACC values"
    assert (
        result["Capital_Recovery_Period"] == [150, 250]
    ).all(), "Should preserve Capital_Recovery_Period values"
    assert (result["Lifetime"] == [1, 2]).all(), "Should preserve Lifetime values"
    assert (
        result["Min_Retired_Cap_MW"] == [1, 2]
    ).all(), "Should preserve Min_Retired_Cap_MW values"
    assert (
        result["Min_Retired_Energy_Cap_MW"] == [1, 2]
    ).all(), "Should preserve Min_Retired_Energy_Cap_MW values"
    assert (
        result["Min_Retired_Charge_Cap_MW"] == [1, 2]
    ).all(), "Should preserve Min_Retired_Charge_Cap_MW values"


def test_create_multistage_df_missing_cols():
    """Test behavior when requested columns don't exist."""
    input_df = pd.DataFrame(
        {
            "Resource": ["gen_1", "gen_2"],
            "WACC": [100, 200],
            "Capital_Recovery_Period": [150, 250],
            "Lifetime": [1, 2],
            "Other_Col": [1, 2],
        }
    )

    multistage_cols = [
        "WACC",
        "Capital_Recovery_Period",
        "Lifetime",
        "Min_Retired_Cap_MW",
        "Min_Retired_Energy_Cap_MW",
        "Min_Retired_Charge_Cap_MW",
    ]  # Stage_2 and Stage_3 don't exist

    result = create_multistage_df(input_df.copy(), multistage_cols)

    assert list(result.columns) == [
        "Resource",
        "WACC",
        "Capital_Recovery_Period",
        "Lifetime",
    ], "Should only include existing columns"
    assert len(result.columns) == 4, "Should not include non-existent columns"


def test_create_multistage_df_inplace_modification():
    """Test that original DataFrame is modified correctly."""
    input_df = pd.DataFrame(
        {
            "Resource": ["gen_1", "gen_2"],
            "WACC": [100, 200],
            "Capital_Recovery_Period": [150, 250],
            "Lifetime": [1, 2],
            "Min_Retired_Cap_MW": [1, 2],
            "Min_Retired_Energy_Cap_MW": [1, 2],
            "Min_Retired_Charge_Cap_MW": [1, 2],
            "Other_Col": [1, 2],
        }
    )

    multistage_cols = [
        "WACC",
        "Capital_Recovery_Period",
        "Lifetime",
        "Min_Retired_Cap_MW",
        "Min_Retired_Energy_Cap_MW",
        "Min_Retired_Charge_Cap_MW",
    ]

    _ = create_multistage_df(input_df, multistage_cols)

    assert list(input_df.columns) == [
        "Resource",
        "Other_Col",
    ], "Should remove multistage columns from original DataFrame"
    assert "WACC" not in input_df.columns, "WACC should be removed"
    assert (
        "Capital_Recovery_Period" not in input_df.columns
    ), "Capital_Recovery_Period should be removed"
    assert "Lifetime" not in input_df.columns, "Lifetime should be removed"
    assert (
        "Min_Retired_Cap_MW" not in input_df.columns
    ), "Min_Retired_Cap_MW should be removed"
    assert (
        "Min_Retired_Energy_Cap_MW" not in input_df.columns
    ), "Min_Retired_Energy_Cap_MW should be removed"
    assert (
        "Min_Retired_Charge_Cap_MW" not in input_df.columns
    ), "Min_Retired_Charge_Cap_MW should be removed"


def test_create_multistage_df_empty_cols():
    """Test behavior with empty multistage columns list."""
    input_df = pd.DataFrame(
        {
            "Resource": ["gen_1", "gen_2"],
            "WACC": [100, 200],
            "Capital_Recovery_Period": [150, 250],
            "Lifetime": [1, 2],
            "Min_Retired_Cap_MW": [1, 2],
            "Min_Retired_Energy_Cap_MW": [1, 2],
            "Min_Retired_Charge_Cap_MW": [1, 2],
            "Other_Col": [1, 2],
        }
    )

    result = create_multistage_df(input_df.copy(), [])

    assert list(result.columns) == [
        "Resource"
    ], "Should only contain Resource column when no multistage columns specified"
    assert len(result) == 2, "Should preserve all rows"


def test_create_multistage_df_data_types():
    """Test preservation of data types."""
    input_df = pd.DataFrame(
        {
            "Resource": ["gen_1", "gen_2"],
            "WACC": [100.0, 200.0],  # float
            "Capital_Recovery_Period": [1, 2],  # int
            "Lifetime": [10, 20],  # int
        }
    )

    multistage_cols = ["WACC", "Capital_Recovery_Period", "Lifetime"]

    result = create_multistage_df(input_df.copy(), multistage_cols)

    assert result["WACC"].dtype == float, "Should preserve float dtype"
    assert result["Capital_Recovery_Period"].dtype == int, "Should preserve int dtype"
    assert result["Lifetime"].dtype == int, "Should preserve int dtype"


def test_create_multistage_df_empty_df():
    """Test behavior with empty DataFrame."""
    input_df = pd.DataFrame(
        columns=["Resource", "WACC", "Capital_Recovery_Period", "Lifetime"]
    )
    multistage_cols = ["WACC", "Capital_Recovery_Period", "Lifetime"]

    result = create_multistage_df(input_df.copy(), multistage_cols)

    assert result.empty, "Should return empty DataFrame"
    assert list(result.columns) == [
        "Resource",
        "WACC",
        "Capital_Recovery_Period",
        "Lifetime",
    ], "Should preserve column structure even with empty DataFrame"


@pytest.fixture
def folder_structure():
    """Create a test folder structure."""
    return FolderStructure(
        resource=Path("test_resources"),
        policy_assignments=Path("test_policies"),
        system=Path("test_system"),
        policy=Path("test_policy"),
    )


def test_split_generators_basic(folder_structure, sample_gen_data):
    """Test basic functionality of split_generators_data."""
    result = split_generators_data(folder_structure, sample_gen_data)

    # Check that we get a list of GenXInputData objects
    assert isinstance(result, list)
    assert all(isinstance(x, GenXInputData) for x in result)

    # Check that R_ID is dropped
    assert all("R_ID" not in data.dataframe.columns for data in result)

    # Verify we have the expected number of output files
    # (THERM, STOR, VRE, MUST_RUN, FLEX, HYDRO, ESR policy, CapRes policy, and multistage data)
    resource_files = [
        data for data in result if data.folder == folder_structure.resource
    ]
    policy_files = [
        data for data in result if data.folder == folder_structure.policy_assignments
    ]

    assert len(resource_files) > 0, "Should have resource files"
    assert len(policy_files) > 0, "Should have policy files"


def test_split_generators_resource_types(folder_structure, sample_gen_data):
    """Test that each resource type is properly separated."""
    result = split_generators_data(folder_structure, sample_gen_data)

    # Check THERM resources
    therm_data = next(data for data in result if data.tag == "THERM")
    assert len(therm_data.dataframe) == 2, "Should have 2 THERM resources"
    assert "Model" in therm_data.dataframe.columns, "THERM should have Model column"

    # Check STOR resources
    stor_data = next(data for data in result if data.tag == "STOR")
    assert len(stor_data.dataframe) == 2, "Should have 2 STOR resources"
    assert "Model" in stor_data.dataframe.columns, "STOR should have Model column"

    # Check VRE resources
    vre_data = next(data for data in result if data.tag == "VRE")
    assert len(vre_data.dataframe) == 2, "Should have 2 VRE resources"
    assert "Model" not in vre_data.dataframe.columns, "VRE should not have Model column"
    assert (
        "Num_VRE_Bins" in vre_data.dataframe.columns
    ), "VRE should have Num_VRE_Bins column"

    # Check MUST_RUN resources
    must_run_data = next(data for data in result if data.tag == "MUST_RUN")
    assert len(must_run_data.dataframe) == 1, "Should have 1 MUST_RUN resources"
    assert (
        "Model" not in must_run_data.dataframe.columns
    ), "MUST_RUN should not have Model column"

    # Check FLEX resources
    flex_data = next(data for data in result if data.tag == "FLEX")
    assert len(flex_data.dataframe) == 1, "Should have 1 FLEX resources"
    assert (
        "Model" not in flex_data.dataframe.columns
    ), "FLEX should not have Model column"
    assert (
        "Num_VRE_Bins" not in flex_data.dataframe.columns
    ), "FLEX should not have Num_VRE_Bins column"
    assert (
        "Max_Flexible_Demand_Advance" in flex_data.dataframe.columns
    ), "FLEX should have Max_Flexible_Demand_Advance column"
    assert (
        "Max_Flexible_Demand_Delay" in flex_data.dataframe.columns
    ), "FLEX should have Max_Flexible_Demand_Delay column"

    # Check HYDRO resources
    hydro_data = next(data for data in result if data.tag == "HYDRO")
    assert len(hydro_data.dataframe) == 1, "Should have 1 HYDRO resources"
    assert (
        "Model" not in hydro_data.dataframe.columns
    ), "HYDRO should not have Model column"
    assert (
        "Num_VRE_Bins" not in hydro_data.dataframe.columns
    ), "HYDRO should not have Num_VRE_Bins column"
    assert (
        "Eff_Down" in hydro_data.dataframe.columns
    ), "Even though the column has only zeros, HYDRO should have Eff_Down column because it's a required column"
    assert "Eff_Up" in hydro_data.dataframe.columns, "HYDRO should have Eff_Up column"
    assert (
        "Hydro_Energy_to_Power_Ratio" in hydro_data.dataframe.columns
    ), "HYDRO should have Hydro_Energy_to_Power_Ratio column"
    assert "LDS" in hydro_data.dataframe.columns, "HYDRO should have LDS column"
    assert (
        "Min_Power" in hydro_data.dataframe.columns
    ), "HYDRO should have Min_Power column"
    assert (
        "Ramp_Up_Percentage" in hydro_data.dataframe.columns
    ), "HYDRO should have Ramp_Up_Percentage column"
    assert (
        "Ramp_Dn_Percentage" in hydro_data.dataframe.columns
    ), "HYDRO should have Ramp_Dn_Percentage column"


def test_split_generators_policy_data(folder_structure, sample_gen_data):
    """Test that policy data is properly processed."""
    result = split_generators_data(folder_structure, sample_gen_data)

    # Check ESR policy data
    esr_data = next(data for data in result if data.tag == "RES_ESR")
    assert all(col in esr_data.dataframe.columns for col in ["ESR_1", "ESR_2"])
    assert len(esr_data.dataframe) > 0, "Should have ESR policy data"

    # Check Derating_factor policy data
    cap_res_data = next(data for data in result if data.tag == "RES_CAP_RES")
    assert "Derating_factor_1" in cap_res_data.dataframe.columns
    assert len(cap_res_data.dataframe) > 0, "Should have Derating_factor policy data"

    # Check Min_Cap policy data
    min_cap_data = next(data for data in result if data.tag == "RES_MIN_CAP")
    assert "Min_Cap_1" in min_cap_data.dataframe.columns
    assert len(min_cap_data.dataframe) > 0, "Should have Min_Cap policy data"

    # Check Max_Cap policy data
    max_cap_data = next(data for data in result if data.tag == "RES_MAX_CAP")
    assert "Max_Cap_1" in max_cap_data.dataframe.columns
    assert len(max_cap_data.dataframe) > 0, "Should have Max_Cap policy data"


def test_split_generators_multistage(folder_structure, sample_gen_data):
    """Test that multistage data is properly processed."""
    result = split_generators_data(folder_structure, sample_gen_data)

    multistage_data = next(data for data in result if data.tag == "MULTISTAGE")
    assert all(
        col in multistage_data.dataframe.columns
        for col in ["WACC", "Capital_Recovery_Period", "Lifetime"]
    )
    assert (
        len(multistage_data.dataframe) == 9
    ), "Should have all rows in multistage data"


def test_split_generators_empty_data(folder_structure):
    """Test behavior with empty generator data."""
    empty_df = pd.DataFrame(columns=["Resource", "THERM", "ESR_1"])
    result = split_generators_data(folder_structure, empty_df)

    assert isinstance(result, list)
    assert len(result) == 0, "Should return empty list for empty input"


def test_split_generators_missing_columns(folder_structure, sample_gen_data):
    """Test behavior when optional columns are missing."""
    # Remove some columns
    df_subset = sample_gen_data.drop(columns=["New_Build", "R_ID"])
    result = split_generators_data(folder_structure, df_subset)

    assert isinstance(result, list)
    assert len(result) > 0, "Should still process data without optional columns"


def test_split_generators_data_integrity(folder_structure, sample_gen_data):
    """Test that data values are preserved correctly."""
    result = split_generators_data(folder_structure, sample_gen_data)

    # Check that original values are preserved in appropriate output files
    for data in result:
        if data.tag == "THERM":
            assert (
                data.dataframe["Resource"].isin(["therm_nc", "therm_uc"]).all()
            ), "THERM resources should match original data"
        elif data.tag == "STOR":
            assert (
                data.dataframe["Resource"].isin(["stor_sym", "stor_asym"]).all()
            ), "STOR resources should match original data"
        elif data.tag == "VRE":
            assert (
                data.dataframe["Resource"].isin(["vre_1", "vre_2"]).all()
            ), "VRE resources should match original data"
        elif data.tag == "MUST_RUN":
            assert (
                data.dataframe["Resource"].isin(["must_run_1"]).all()
            ), "MUST_RUN resources should match original data"
        elif data.tag == "FLEX":
            assert (
                data.dataframe["Resource"].isin(["flex_1"]).all()
            ), "FLEX resources should match original data"
        elif data.tag == "HYDRO":
            assert (
                data.dataframe["Resource"].isin(["hydro_1"]).all()
            ), "HYDRO resources should match original data"
        elif data.tag == "MULTISTAGE":
            assert (
                data.dataframe["WACC"]
                == [0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05]
            ).all(), "Multistage data should preserve original values"


def test_split_generators_newbuild_canretire(folder_structure):
    """Test New_Build and Can_Retire column handling."""
    df = pd.DataFrame(
        {"Resource": ["gen_1", "gen_2"], "New_Build": [1, 0], "THERM": [2, 0]}
    )

    result = split_generators_data(folder_structure, df)

    # Find THERM resource data
    therm_data = next(data for data in result if data.tag == "THERM")
    assert (
        "Can_Retire" in therm_data.dataframe.columns
    ), "Should add Can_Retire column based on New_Build"


@pytest.fixture
def case_folder(tmp_path):
    """Create a temporary case folder structure."""
    return tmp_path / "test_case"


@pytest.fixture
def sample_genx_data_dict():
    """Create sample data dictionary with all required DataFrames."""
    return {
        "gen_data": pd.DataFrame(
            {
                "Resource": ["gen_1", "gen_2"],
                "THERM": [2, 1],
                "ESR_1": [1, 0],
                "CapRes_1": [0.8, 0.9],
                "MinCapTag_1": [1, 0],
                "MaxCapTag_1": [0, 1],
                "Lifetime": [10, 20],
            }
        ),
        "gen_variability": pd.DataFrame({"Resource": ["gen_1"], "Var_1": [0.5]}),
        "demand_data": pd.DataFrame({"Time": range(24), "Load": [100] * 24}),
        "period_map": pd.DataFrame({"Period": range(12), "Map": ["Jan"] * 12}),
        "rep_period": pd.DataFrame({"Period": range(12), "Weight": [1] * 12}),
        "network": pd.DataFrame({"Line": ["L1"], "From": ["A"], "To": ["B"]}),
        "op_reserves": pd.DataFrame({"Reserve": ["R1"], "Requirement": [0.1]}),
        "fuels": pd.DataFrame({"Fuel": ["Coal"], "Price": [50]}),
        "esr": pd.DataFrame({"Year": [2030], "Target": [0.5]}),
        "cap_reserves": pd.DataFrame({"Period": [1], "Margin": [0.15]}),
        "co2_cap": pd.DataFrame({"Year": [2030], "Cap": [1000]}),
        "min_cap": pd.DataFrame({"Resource": ["gen_1"], "Min": [100]}),
        "max_cap": pd.DataFrame({"Resource": ["gen_1"], "Max": [500]}),
    }


def test_process_genx_data_basic(case_folder, sample_genx_data_dict):
    """Test basic functionality of process_genx_data."""
    result = process_genx_data(case_folder, sample_genx_data_dict)

    # Check that we get a list of GenXInputData objects
    assert isinstance(result, list)
    assert all(isinstance(x, GenXInputData) for x in result)

    # Check that all expected files are present
    expected_tags = {
        "THERM",
        "RES_ESR",
        "RES_CAP_RES",
        "RES_MIN_CAP",
        "RES_MAX_CAP",
        "MULTISTAGE",
        "GENERATORS_VARIABILITY",
        "DEMAND",
        "PERIOD_MAP",
        "REP_PERIOD",
        "NETWORK",
        "OP_RESERVES",
        "FUELS",
        "ESR",
        "CAP_RESERVES",
        "CO2_CAP",
        "MIN_CAP",
        "MAX_CAP",
    }
    result_tags = {data.tag for data in result}
    assert expected_tags == result_tags, "All expected data types should be present"


def test_process_genx_data_folder_structure(case_folder, sample_genx_data_dict):
    """Test that files are assigned to correct folders."""
    result = process_genx_data(case_folder, sample_genx_data_dict)

    # Check system folder assignments
    system_files = [data for data in result if data.folder == case_folder / "system"]
    system_tags = {
        "GENERATORS_VARIABILITY",
        "DEMAND",
        "PERIOD_MAP",
        "REP_PERIOD",
        "NETWORK",
        "OP_RESERVES",
        "FUELS",
    }
    assert {data.tag for data in system_files} == system_tags

    # Check policy folder assignments
    policy_files = [data for data in result if data.folder == case_folder / "policies"]
    policy_tags = {"ESR", "CAP_RESERVES", "CO2_CAP", "MIN_CAP", "MAX_CAP"}
    assert {data.tag for data in policy_files} == policy_tags


def test_process_genx_data_file_names(case_folder, sample_genx_data_dict):
    """Test that correct file names are assigned."""
    result = process_genx_data(case_folder, sample_genx_data_dict)

    expected_files = {
        "THERM": "Thermal.csv",
        "RES_ESR": "Resource_energy_share_requirement.csv",
        "RES_CAP_RES": "Resource_capacity_reserve_margin.csv",
        "RES_MIN_CAP": "Resource_minimum_capacity_requirement.csv",
        "RES_MAX_CAP": "Resource_maximum_capacity_requirement.csv",
        "MULTISTAGE": "Resource_multistage_data.csv",
        "GENERATORS_VARIABILITY": "Generators_variability.csv",
        "DEMAND": "Demand_data.csv",
        "PERIOD_MAP": "Period_map.csv",
        "REP_PERIOD": "Representative_Period.csv",
        "NETWORK": "Network.csv",
        "OP_RESERVES": "Operational_reserves.csv",
        "FUELS": "Fuels_data.csv",
        "ESR": "Energy_share_requirement.csv",
        "CAP_RESERVES": "Capacity_reserve_margin.csv",
        "CO2_CAP": "CO2_cap.csv",
        "MIN_CAP": "Minimum_capacity_requirement.csv",
        "MAX_CAP": "Maximum_capacity_requirement.csv",
    }

    for data in result:
        if data.tag in expected_files:
            assert (
                data.file_name == expected_files[data.tag]
            ), f"File name mismatch for {data.tag}"


def test_process_genx_data_empty_dataframes(case_folder, sample_genx_data_dict):
    """Test handling of empty DataFrames."""
    # Modify some DataFrames to be empty
    sample_genx_data_dict["demand_data"] = pd.DataFrame()
    sample_genx_data_dict["network"] = pd.DataFrame()

    result = process_genx_data(case_folder, sample_genx_data_dict)

    # Check that empty DataFrames are still included
    tags = {data.tag for data in result}
    assert "DEMAND" in tags
    assert "NETWORK" in tags


def test_process_genx_data_generators_split(case_folder, sample_genx_data_dict):
    """Test that generator data is properly split."""
    result = process_genx_data(case_folder, sample_genx_data_dict)

    # Find generator-related outputs
    resource_folder = case_folder / "resources"
    gen_files = [data for data in result if data.folder == resource_folder]

    assert any(
        data.tag == "THERM" for data in gen_files
    ), "Should have THERM resources from generator split"
    assert any(
        data.tag == "MULTISTAGE" for data in gen_files
    ), "Should have multistage data from generator split"


def test_process_genx_data_dataframe_integrity(case_folder, sample_genx_data_dict):
    """Test that DataFrame contents are preserved."""
    result = process_genx_data(case_folder, sample_genx_data_dict)

    for data in result:
        if data.tag == "DEMAND":
            assert len(data.dataframe) == 24, "Demand data should have 24 rows"
        elif data.tag == "FUELS":
            assert (
                data.dataframe["Fuel"].iloc[0] == "Coal"
            ), "Fuel data should preserve values"
        elif data.tag == "ESR":
            assert (
                data.dataframe["Target"].iloc[0] == 0.5
            ), "ESR data should preserve values"


def test_process_genx_data_old_format():
    case_folder = Path("/test_case_folder")
    genx_data_dict = {
        "gen_data": pd.DataFrame({"col1": [1, 2], "col2": [3, 4]}),
        "gen_variability": pd.DataFrame({"var1": [0.1, 0.2], "var2": [0.3, 0.4]}),
        "demand_data": pd.DataFrame({"Demand_1": [100, 200], "Demand_2": [300, 400]}),
        "period_map": pd.DataFrame({"period": [1, 2], "map": [3, 4]}),
        "rep_period": pd.DataFrame({"rep1": [5, 6], "rep2": [7, 8]}),
        "network": pd.DataFrame({"net1": [9, 10], "net2": [11, 12]}),
        "op_reserves": pd.DataFrame({"res1": [13, 14], "res2": [15, 16]}),
        "fuels": pd.DataFrame({"fuel1": [17, 18], "fuel2": [19, 20]}),
        "esr": pd.DataFrame({"esr1": [21, 22], "esr2": [23, 24]}),
        "cap_reserves": pd.DataFrame({"cap1": [25, 26], "cap2": [27, 28]}),
        "co2_cap": pd.DataFrame({"co2_1": [29, 30], "co2_2": [31, 32]}),
        "min_cap": pd.DataFrame({"min1": [33, 34], "min2": [35, 36]}),
        "max_cap": pd.DataFrame({"max1": [37, 38], "max2": [39, 40]}),
    }

    result = process_genx_data_old_format(case_folder, genx_data_dict)

    assert len(result) == 13

    expected_tags = [
        "GENERATORS_DATA",
        "GENERATORS_VARIABILITY",
        "DEMAND",
        "PERIOD_MAP",
        "REP_PERIOD",
        "NETWORK",
        "OP_RESERVES",
        "FUELS",
        "ESR",
        "CAP_RESERVES",
        "CO2_CAP",
        "MIN_CAP",
        "MAX_CAP",
    ]

    for i, tag in enumerate(expected_tags):
        assert result[i].tag == tag
        assert result[i].folder == case_folder
        assert isinstance(result[i].dataframe, pd.DataFrame)

    assert "None" in genx_data_dict["fuels"].columns
    assert all(genx_data_dict["demand_data"].columns.str.startswith("Load_"))


def test_floor_retirement_requirements_floors_to_capacity_precision():
    """Rounding both sides of the retirement constraint independently can let the
    parts exceed the whole (issue #491), so requirements are floored."""
    df = pd.DataFrame(
        {
            "Resource": ["Wind_1"] * 3,
            "Existing_Cap_MW": [1000.04] * 3,
            "Min_Retired_Cap_MW": [600.02, 400.02, 0.02],
        }
    )
    rounded = round_col_values(df)
    assert rounded["Existing_Cap_MW"].unique().tolist() == [1000.0]
    # Rounding each side to its own nearest tenth leaves the requirements totaling
    # 1000.1 MW against 1000.0 MW available, so GenX has no feasible solution.
    assert rounded["Min_Retired_Cap_MW"].sum() > rounded["Existing_Cap_MW"].max()
    floored = floor_retirement_requirements(rounded)
    assert floored["Min_Retired_Cap_MW"].tolist() == [600.0, 400.0, 0.0]
    assert floored["Min_Retired_Cap_MW"].sum() <= floored["Existing_Cap_MW"].max()


def test_floor_retirement_requirements_preserves_exact_values():
    df = pd.DataFrame(
        {
            "Resource": ["A", "B", "C"],
            "Min_Retired_Cap_MW": [100.0, 0.0, 5.0],
        }
    )
    out = floor_retirement_requirements(df)
    assert out["Min_Retired_Cap_MW"].tolist() == [100.0, 0.0, 5.0]

    # Values stored just below an exact multiple only because of float noise keep
    # the exact value instead of dropping a whole precision step.
    noisy = pd.DataFrame({"Resource": ["A"], "Min_Retired_Cap_MW": [99.999999999999]})
    assert floor_retirement_requirements(noisy)["Min_Retired_Cap_MW"][0] == 100.0


def test_floor_retirement_requirements_pairs_each_energy_column():
    df = pd.DataFrame(
        {
            "Resource": ["Storage_1", "Storage_1"],
            "Existing_Cap_MWh": [500.09, 500.09],
            "Min_Retired_Energy_Cap_MW": [250.09, 250.09],
        }
    )
    out = floor_retirement_requirements(df)
    assert out["Min_Retired_Energy_Cap_MW"].tolist() == [250.0, 250.0]


def test_floor_retirement_requirements_honors_custom_precision():
    df = pd.DataFrame({"Resource": ["A"], "Min_Retired_Cap_MW": [600.02]})
    out = floor_retirement_requirements(df, col_round_val={"Existing_Cap_MW": 3})
    assert out["Min_Retired_Cap_MW"][0] == 600.02

    out = floor_retirement_requirements(
        pd.DataFrame({"Resource": ["A"], "Min_Retired_Cap_MW": [600.02]}),
        col_round_val={"Existing_Cap_MW": 0},
    )
    assert out["Min_Retired_Cap_MW"][0] == 600.0


def test_floor_retirement_requirements_ignores_absent_columns_and_fills_nan():
    plain = pd.DataFrame({"Resource": ["A"], "Existing_Cap_MW": [1.2345]})
    assert floor_retirement_requirements(plain).equals(plain)

    with_nan = pd.DataFrame(
        {"Resource": ["A", "B"], "Min_Retired_Cap_MW": [np.nan, 12.39]}
    )
    out = floor_retirement_requirements(with_nan)
    assert out["Min_Retired_Cap_MW"].tolist() == [0.0, 12.3]


def _retire_frame(requirements, capacity=1000.0, cap_col="Existing_Cap_MW"):
    return pd.DataFrame(
        {"Resource": list(requirements), cap_col: [capacity] * len(requirements)}
    )


def test_check_retirement_budget_draws_down_across_periods():
    budget = {}
    check_retirement_budget(_retire_frame(["A", "B"]), "Inputs", 1, budget)
    check_retirement_budget(
        pd.DataFrame(
            {
                "Resource": ["A", "B"],
                "Existing_Cap_MW": [600.0, 400.0],
                "Min_Retired_Cap_MW": [600.0, 0.0],
            }
        ),
        "Inputs",
        2,
        budget,
    )
    check_retirement_budget(
        pd.DataFrame(
            {
                "Resource": ["A", "B"],
                "Existing_Cap_MW": [0.0, 400.0],
                "Min_Retired_Cap_MW": [400.0, 200.0],
            }
        ),
        "Inputs",
        3,
        budget,
    )
    assert budget["Inputs"]["A"]["start"]["mw"] == 1000.0
    assert budget["Inputs"]["A"]["remaining"]["mw"] == 0.0
    # B is only measured against the period 1 snapshot, so retiring 200 of its
    # 1000 MW leaves 800 available for later periods.
    assert budget["Inputs"]["B"]["remaining"]["mw"] == 800.0


def test_check_retirement_budget_allows_retiring_the_entire_budget():
    budget = {}
    check_retirement_budget(_retire_frame(["A"]), "Inputs", 1, budget)
    check_retirement_budget(
        pd.DataFrame(
            {
                "Resource": ["A"],
                "Existing_Cap_MW": [0.0],
                "Min_Retired_Cap_MW": [1000.0],
            }
        ),
        "Inputs",
        2,
        budget,
    )
    assert budget["Inputs"]["A"]["remaining"]["mw"] == 0.0


def test_check_retirement_budget_raises_on_overshoot():
    budget = {}
    check_retirement_budget(_retire_frame(["A"]), "Inputs", 1, budget)
    check_retirement_budget(
        pd.DataFrame(
            {
                "Resource": ["A"],
                "Existing_Cap_MW": [0.0],
                "Min_Retired_Cap_MW": [1000.0],
            }
        ),
        "Inputs",
        2,
        budget,
    )
    with pytest.raises(ValueError) as excinfo:
        check_retirement_budget(
            pd.DataFrame(
                {
                    "Resource": ["A"],
                    "Existing_Cap_MW": [0.0],
                    "Min_Retired_Cap_MW": [1.0],
                }
            ),
            "Inputs",
            3,
            budget,
        )
    message = str(excinfo.value)
    assert "'A' must retire 1.0 of Min_Retired_Cap_MW in period 3" in message
    assert "only 0.0 remains of the 1000.0 Existing_Cap_MW" in message
    assert "retirement_year" in message


def test_check_retirement_budget_reports_every_problem_once():
    budget = {}
    check_retirement_budget(_retire_frame(["A", "B"]), "Inputs", 1, budget)
    with pytest.raises(ValueError) as excinfo:
        check_retirement_budget(
            pd.DataFrame(
                {
                    "Resource": ["A", "B"],
                    "Existing_Cap_MW": [0.0, 0.0],
                    "Min_Retired_Cap_MW": [1001.0, 1000.5],
                }
            ),
            "Inputs",
            2,
            budget,
        )
    message = str(excinfo.value)
    assert "'A' must retire" in message
    assert "'B' must retire" in message


def test_check_retirement_budget_requires_resources_in_first_period():
    budget = {}
    check_retirement_budget(_retire_frame(["A"]), "case1", 1, budget)
    with pytest.raises(ValueError) as excinfo:
        check_retirement_budget(
            pd.DataFrame(
                {
                    "Resource": ["NEW_CLUSTER"],
                    "Existing_Cap_MW": [10.0],
                    "Min_Retired_Cap_MW": [10.0],
                }
            ),
            "case1",
            2,
            budget,
        )
    assert "is not one of the resources in period 1 of case case1" in str(excinfo.value)


def test_check_retirement_budget_clamps_float_noise():
    budget = {}
    check_retirement_budget(_retire_frame(["A"]), "Inputs", 1, budget)
    check_retirement_budget(
        pd.DataFrame(
            {
                "Resource": ["A"],
                "Existing_Cap_MW": [0.0],
                # 600.0000000000001 is what a long sum of capacities can leave behind.
                "Min_Retired_Cap_MW": [600.0 + 4e-13],
            }
        ),
        "Inputs",
        2,
        budget,
    )
    check_retirement_budget(
        pd.DataFrame(
            {
                "Resource": ["A"],
                "Existing_Cap_MW": [0.0],
                "Min_Retired_Cap_MW": [400.0 - 4e-13],
            }
        ),
        "Inputs",
        3,
        budget,
    )
    assert budget["Inputs"]["A"]["remaining"]["mw"] == 0.0


def test_check_retirement_budget_tracks_cases_separately():
    budget = {}
    check_retirement_budget(_retire_frame(["A"]), "case1", 1, budget)
    check_retirement_budget(_retire_frame(["A"]), "case2", 1, budget)
    requirement = pd.DataFrame(
        {"Resource": ["A"], "Existing_Cap_MW": [0.0], "Min_Retired_Cap_MW": [1000.0]}
    )
    check_retirement_budget(requirement, "case1", 2, budget)
    # case2 still has its full budget even though case1 spent all of its own.
    assert budget["case1"]["A"]["remaining"]["mw"] == 0.0
    assert budget["case2"]["A"]["remaining"]["mw"] == 1000.0


def test_check_retirement_budget_allows_a_frame_without_retirement_columns():
    """Single-period cases write no Min_Retired columns and must stay untouched."""
    budget = {}
    no_retirements = pd.DataFrame({"Resource": ["A"], "Existing_Cap_MW": [100.0]})
    check_retirement_budget(no_retirements, "Inputs", 1, budget)
    check_retirement_budget(no_retirements, "Inputs", 2, budget)
    assert budget["Inputs"]["A"]["remaining"] == budget["Inputs"]["A"]["start"]


def test_check_retirement_budget_skips_untraceable_capacity_columns():
    """Min_Retired_Charge_Cap_MW has no capacity column in PowerGenome output, so a
    requirement for it cannot be checked and must not raise."""
    budget = {}
    charge_only = pd.DataFrame(
        {
            "Resource": ["A"],
            "Min_Retired_Charge_Cap_MW": [50.0],
        }
    )
    check_retirement_budget(charge_only, "Inputs", 1, budget)
    check_retirement_budget(charge_only, "Inputs", 2, budget)
    assert np.isinf(budget["Inputs"]["A"]["remaining"]["charge_mw"])


def test_check_retirement_budget_warns_when_first_period_is_missing(caplog):
    budget = {}
    with caplog.at_level(logging.WARNING):
        check_retirement_budget(
            pd.DataFrame(
                {
                    "Resource": ["A"],
                    "Existing_Cap_MW": [100.0],
                    "Min_Retired_Cap_MW": [10.0],
                }
            ),
            "late_case",
            3,
            budget,
        )
    assert "late_case is being checked for retirement budgets starting in period 3" in (
        caplog.text
    )
    assert budget["late_case"]["A"]["remaining"]["mw"] == 90.0


def test_cap_retire_within_period_sums_units_retiring_in_the_window():
    gens = pd.DataFrame(
        {
            "Resource": ["A", "A", "A", "B"],
            "retirement_year": [2032, 2035, 2045, 2029],
            "capacity_mw": [600.02, 400.02, 100.0, 50.0],
            "capacity_mwh": [0.0, 1200.07, 50.0, 10.0],
        }
    )
    retired = cap_retire_within_period(gens, 2031, 2040, "capacity_mw")
    assert retired["Resource"].tolist() == ["A"]
    assert retired["Min_Retired_Cap_MW"].tolist() == [1000.04]
    assert retired["Min_Retired_Energy_Cap_MW"].tolist() == [1200.07]
    assert retired["Min_Retired_Charge_Cap_MW"].tolist() == [0]


def test_floored_requirements_never_exceed_rounded_capacity():
    """The invariant GenX needs: the retirement requirements written for later
    periods can never outweigh the capacity available in the first period."""
    gens = pd.DataFrame(
        {
            "Resource": ["A", "A"],
            "retirement_year": [2035, 2045],
            "capacity_mw": [600.02, 400.02],
            "capacity_mwh": [0.0, 0.0],
        }
    )
    # Both units are still operating in the first planning period.
    period_1 = round_col_values(
        pd.DataFrame({"Resource": ["A"], "Existing_Cap_MW": [1000.04]})
    )
    assert period_1["Existing_Cap_MW"][0] == 1000.0

    requirements = [
        cap_retire_within_period(gens, first, last, "capacity_mw")
        for first, last in ((2031, 2040), (2041, 2050))
    ]
    assert sum(r["Min_Retired_Cap_MW"].sum() for r in requirements) == pytest.approx(
        1000.04
    )

    # Rounded to the nearest tenth on both sides, the requirements would outweigh
    # the available capacity and the GenX model would be infeasible.
    budget = {}
    check_retirement_budget(period_1, "Inputs", 1, budget)
    with pytest.raises(ValueError):
        for period, required in zip((2, 3), requirements):
            check_retirement_budget(required, "Inputs", period, budget)

    budget = {}
    check_retirement_budget(period_1, "Inputs", 1, budget)
    for period, required in zip((2, 3), requirements):
        check_retirement_budget(
            floor_retirement_requirements(required), "Inputs", period, budget
        )
    assert budget["Inputs"]["A"]["remaining"]["mw"] == 0.0


class TestCheckExistingStorageDuration:
    @staticmethod
    def _gens():
        return pd.DataFrame(
            {
                "Resource": [
                    "A_pumped_storage_1",  # 76 h, above max
                    "B_pumped_storage_1",  # 4 h, below min
                    "C_pumped_storage_1",  # 10 h, within bounds
                    "C_pumped_storage_new",  # new build, no existing capacity
                    "C_battery_1",  # 4 h, no duration bounds
                    "C_natural_gas_1",  # not storage
                ],
                "Existing_Cap_MW": [2246.9, 30.0, 100.0, 0.0, 50.0, 500.0],
                "Existing_Cap_MWh": [170779.1, 120.0, 1000.0, 0.0, 200.0, 0.0],
                "Min_Duration": [8, 8, 8, 8, np.nan, np.nan],
                "Max_Duration": [20, 20, 20, 20, np.nan, np.nan],
                "Can_Retire": [1, 0, 1, 1, 1, 1],
            }
        )

    def test_warns_and_lists_conflicts(self, caplog):
        df = self._gens()
        with caplog.at_level(logging.WARNING):
            out = check_existing_storage_duration(df)
        pd.testing.assert_frame_equal(out, self._gens())
        assert "2 existing storage resource(s)" in caplog.text
        assert "A_pumped_storage_1" in caplog.text
        assert "B_pumped_storage_1" in caplog.text
        assert "C_pumped_storage_1" not in caplog.text
        assert "C_battery_1" not in caplog.text

    def test_no_warning_within_bounds(self, caplog):
        df = self._gens().iloc[2:]
        with caplog.at_level(logging.WARNING):
            check_existing_storage_duration(df)
        assert caplog.text == ""

    def test_zero_max_duration_ignored(self, caplog):
        df = pd.DataFrame(
            {
                "Resource": ["A_battery_1"],
                "Existing_Cap_MW": [10.0],
                "Existing_Cap_MWh": [40.0],
                "Min_Duration": [1.0],
                "Max_Duration": [0.0],
            }
        )
        with caplog.at_level(logging.WARNING):
            check_existing_storage_duration(df)
        assert caplog.text == ""

    def test_rounding_tolerance(self, caplog):
        df = pd.DataFrame(
            {
                "Resource": ["A_battery_1"],
                "Existing_Cap_MW": [3.0],
                "Existing_Cap_MWh": [11.999],
                "Min_Duration": [4.0],
                "Max_Duration": [4.0],
            }
        )
        with caplog.at_level(logging.WARNING):
            check_existing_storage_duration(df)
        assert caplog.text == ""

    def test_missing_columns_noop(self, caplog):
        df = pd.DataFrame({"Resource": ["A"], "Existing_Cap_MW": [1.0]})
        with caplog.at_level(logging.WARNING):
            out = check_existing_storage_duration(df)
        assert out is df
        assert caplog.text == ""
