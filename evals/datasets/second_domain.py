"""Second domain: a seeded 60-person staff list, uploaded as an Excel workbook.

Like samples/employees.xlsx, but generated from typed records so the gold never
has to read a workbook (design §3.3 forbids openpyxl in ground-truth code).
"""

import random
from datetime import date, timedelta
from decimal import Decimal
from typing import Any

FIRST = ("Amina", "Brian", "Chloe", "David", "Esther", "Felix", "Grace", "Hassan", "Irene", "James")
LAST = ("Achieng", "Barasa", "Chege", "Njoroge", "Otieno", "Wanjiru")
DEPARTMENTS = ("Sales", "IT", "Finance", "HR", "Operations")
CITIES = ("Nairobi", "Mombasa", "Kisumu")
BASE_SALARY = {"Sales": 52000, "IT": 68000, "Finance": 61000, "HR": 48000, "Operations": 50000}
SEED = 11


def records() -> list[dict[str, Any]]:
    rng = random.Random(SEED)
    names = [f"{first} {last}" for first in FIRST for last in LAST]
    rng.shuffle(names)
    out = []
    for i, name in enumerate(names):
        department = rng.choice(DEPARTMENTS)
        score = None if rng.random() < 0.1 else Decimal(rng.randint(20, 50)) / 10
        out.append(
            {
                "employee_id": f"E{i + 1:03d}",
                "name": name,
                "department": department,
                "city": rng.choice(CITIES),
                "salary": BASE_SALARY[department] + 500 * rng.randint(0, 30),
                "start_date": date(2015, 1, 1) + timedelta(days=rng.randrange(365 * 10)),
                "remote": rng.random() < 0.35,
                "performance_score": score,
            }
        )
    return out


def employees(Field: Any, Dataset: Any) -> Any:
    fields = (
        Field("employee_id", "Employee ID", "text"),
        Field("name", "Name", "text"),
        Field("department", "Department", "text"),
        Field("city", "City", "text"),
        Field("salary", "Salary", "int"),
        Field("start_date", "Start Date", "date"),
        Field("remote", "Remote", "bool"),
        Field("performance_score", "Performance Score", "decimal"),
    )
    return Dataset(
        key="employees",
        filename="employees_2025.xlsx",
        fields=fields,
        records=tuple(records()),
        description="60 seeded employees across 5 departments and 3 cities (Excel workbook)",
        declared={
            "salary": {"detected_type": "integer"},
            "start_date": {"detected_type": "datetime"},
            "remote": {"detected_type": "boolean"},
            "performance_score": {"detected_type": "float"},
            "department": {"detected_type": "text", "restriction": None},
        },
    )
