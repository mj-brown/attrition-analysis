import pandas as pd
import pytest

from src.load_data import REQUIRED_COLUMNS, clean_employee_data, load_employee_data


def make_raw(**overrides):
    """One clean employee row; pass column=value to change it."""
    row = {
        "employee_id": 1,
        "department": "Sales",
        "age": 30,
        "monthly_income": 5000,
        "job_satisfaction": 2,
        "overtime": "Yes",
        "travel_frequency": "Frequent",
        "years_at_company": 3,
        "attrition": "Yes",
    }
    row.update(overrides)
    return pd.DataFrame([row])


def test_real_dataset_has_required_columns_and_clean_values():
    df = clean_employee_data(load_employee_data("data/employees.csv"))
    assert set(REQUIRED_COLUMNS).issubset(df.columns)
    assert df["employee_id"].is_unique
    assert set(df["attrition"]) <= {"Yes", "No"}
    assert set(df["overtime"]) <= {"Yes", "No"}
    assert df["job_satisfaction"].between(1, 4).all()


def test_missing_column_raises_clear_error():
    df = make_raw().drop(columns=["overtime"])
    with pytest.raises(ValueError, match="overtime"):
        clean_employee_data(df)


def test_text_is_trimmed_and_attrition_capitalised():
    df = make_raw(department="  Sales ", overtime=" Yes", attrition=" yes ")
    cleaned = clean_employee_data(df)
    assert cleaned.loc[0, "department"] == "Sales"
    assert cleaned.loc[0, "overtime"] == "Yes"
    assert cleaned.loc[0, "attrition"] == "Yes"


def test_blank_values_get_documented_defaults():
    df = make_raw(department=None, overtime=None, travel_frequency=None, job_satisfaction=None)
    cleaned = clean_employee_data(df)
    assert cleaned.loc[0, "department"] == "Unknown"
    assert cleaned.loc[0, "overtime"] == "No"
    assert cleaned.loc[0, "travel_frequency"] == "Rarely"
    assert cleaned.loc[0, "job_satisfaction"] == 3


def test_blank_income_is_filled_with_median():
    df = pd.concat(
        [make_raw(monthly_income=4000), make_raw(monthly_income=6000), make_raw(monthly_income=None)],
        ignore_index=True,
    )
    cleaned = clean_employee_data(df)
    assert cleaned.loc[2, "monthly_income"] == 5000


def test_cleaning_does_not_change_the_original_data():
    df = make_raw(department="  Sales ")
    clean_employee_data(df)
    assert df.loc[0, "department"] == "  Sales "
