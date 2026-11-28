import pandas as pd
import pytest

from src.metrics import (
    attrition_rate,
    attrition_by_department,
    attrition_by_overtime,
    average_income_by_attrition,
    satisfaction_summary,
)


@pytest.fixture
def employees():
    """A small, hand-checkable dataset of 8 employees (3 leavers).

    id  department  overtime  satisfaction  income  left?
    1   Sales       Yes       1             3000    Yes
    2   Sales       No        3             5000    No
    3   Sales       Yes       2             4000    Yes
    4   HR          No        4             7000    No
    5   HR          Yes       2             5000    No
    6   HR          No        3             6000    No
    7   IT          No        4             8000    No
    8   IT          Yes       1             2000    Yes
    """
    return pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4, 5, 6, 7, 8],
            "department": ["Sales", "Sales", "Sales", "HR", "HR", "HR", "IT", "IT"],
            "overtime": ["Yes", "No", "Yes", "No", "Yes", "No", "No", "Yes"],
            "job_satisfaction": [1, 3, 2, 4, 2, 3, 4, 1],
            "monthly_income": [3000, 5000, 4000, 7000, 5000, 6000, 8000, 2000],
            "attrition": ["Yes", "No", "Yes", "No", "No", "No", "No", "Yes"],
        }
    )


# ---------- attrition_rate ----------

def test_attrition_rate_is_leavers_divided_by_all_employees(employees):
    # 3 leavers out of 8 employees = 37.5%
    assert attrition_rate(employees) == 37.5


def test_attrition_rate_is_rounded_to_two_decimals():
    # 1 leaver out of 3 = 33.333...% -> 33.33
    df = pd.DataFrame({"employee_id": [1, 2, 3], "attrition": ["Yes", "No", "No"]})
    assert attrition_rate(df) == 33.33


def test_attrition_rate_is_zero_when_nobody_leaves():
    df = pd.DataFrame({"employee_id": [1, 2], "attrition": ["No", "No"]})
    assert attrition_rate(df) == 0.0


def test_attrition_rate_is_100_when_everyone_leaves():
    df = pd.DataFrame({"employee_id": [1, 2], "attrition": ["Yes", "Yes"]})
    assert attrition_rate(df) == 100.0


# ---------- attrition_by_department ----------

def test_attrition_by_department_columns(employees):
    result = attrition_by_department(employees)
    assert list(result.columns) == ["department", "employees", "leavers", "attrition_rate"]


def test_attrition_by_department_values_sorted_highest_rate_first(employees):
    # Sales: 2 of 3 left = 66.67%, IT: 1 of 2 = 50%, HR: 0 of 3 = 0%
    result = attrition_by_department(employees)
    assert result.to_dict("records") == [
        {"department": "Sales", "employees": 3, "leavers": 2, "attrition_rate": 66.67},
        {"department": "IT", "employees": 2, "leavers": 1, "attrition_rate": 50.0},
        {"department": "HR", "employees": 3, "leavers": 0, "attrition_rate": 0.0},
    ]


def test_attrition_by_department_headcounts_add_up_to_total(employees):
    result = attrition_by_department(employees)
    assert result["employees"].sum() == len(employees)
    assert result["leavers"].sum() == (employees["attrition"] == "Yes").sum()


# ---------- attrition_by_overtime ----------

def test_attrition_by_overtime_values(employees):
    # Overtime "No": 0 of 4 left. Overtime "Yes": 3 of 4 left = 75%
    result = attrition_by_overtime(employees)
    assert result.to_dict("records") == [
        {"overtime": "No", "employees": 4, "leavers": 0, "attrition_rate": 0.0},
        {"overtime": "Yes", "employees": 4, "leavers": 3, "attrition_rate": 75.0},
    ]


# ---------- average_income_by_attrition ----------

def test_average_income_by_attrition_values(employees):
    # Stayers: (5000+7000+5000+6000+8000)/5 = 6200. Leavers: (3000+4000+2000)/3 = 3000
    result = average_income_by_attrition(employees)
    assert result.to_dict("records") == [
        {"attrition": "No", "avg_monthly_income": 6200.0},
        {"attrition": "Yes", "avg_monthly_income": 3000.0},
    ]


def test_average_income_is_rounded_to_two_decimals():
    df = pd.DataFrame({"monthly_income": [1000, 1000, 1001], "attrition": ["No", "No", "No"]})
    result = average_income_by_attrition(df)
    assert result["avg_monthly_income"].iloc[0] == 1000.33


# ---------- satisfaction_summary ----------

def test_satisfaction_summary_values(employees):
    # Score 1: 2 of 2 left, score 2: 1 of 2, scores 3 and 4: 0 of 2
    result = satisfaction_summary(employees)
    assert result.to_dict("records") == [
        {"job_satisfaction": 1, "total_employees": 2, "leavers": 2, "attrition_rate": 100.0},
        {"job_satisfaction": 2, "total_employees": 2, "leavers": 1, "attrition_rate": 50.0},
        {"job_satisfaction": 3, "total_employees": 2, "leavers": 0, "attrition_rate": 0.0},
        {"job_satisfaction": 4, "total_employees": 2, "leavers": 0, "attrition_rate": 0.0},
    ]


def test_satisfaction_rate_uses_group_headcount_not_total_leavers():
    # Guards against the earlier bug, which divided by all leavers (1) and gave 100%.
    df = pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4],
            "job_satisfaction": [1, 1, 4, 4],
            "attrition": ["Yes", "No", "No", "No"],
        }
    )
    result = satisfaction_summary(df)
    assert list(result["attrition_rate"]) == [50.0, 0.0]


# ---------- Consistency across metrics ----------

def test_group_rates_agree_with_overall_rate(employees):
    # Leavers summed across any breakdown should reproduce the overall rate.
    overall = attrition_rate(employees)
    for table in (attrition_by_department(employees), attrition_by_overtime(employees)):
        rebuilt = round(table["leavers"].sum() / table["employees"].sum() * 100, 2)
        assert rebuilt == overall


# ---------- Known bugs (not fixed yet) ----------
# These are marked "xfail": pytest expects them to fail today. strict=True means
# that once the bug is fixed, pytest will flag it so the marker can be removed.

@pytest.mark.xfail(strict=True, reason="Known bug: headcount counts employee_id, so a blank ID is skipped")
def test_department_headcount_includes_rows_with_blank_employee_id():
    df = pd.DataFrame(
        {
            "employee_id": [1, None, 3],
            "department": ["Sales", "Sales", "Sales"],
            "attrition": ["Yes", "Yes", "No"],
        }
    )
    result = attrition_by_department(df)
    assert result["employees"].iloc[0] == 3
    assert result["attrition_rate"].iloc[0] == 66.67


@pytest.mark.xfail(strict=True, reason="Known bug: empty data causes ZeroDivisionError")
def test_attrition_rate_handles_empty_data():
    df = pd.DataFrame({"employee_id": [], "attrition": []})
    assert attrition_rate(df) == 0.0
