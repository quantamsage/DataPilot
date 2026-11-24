"""Helpers to build sample upload files in memory."""

import io
from datetime import datetime

from openpyxl import Workbook

SALES_CSV = (
    "Order ID,Product,Region,Units Sold,Unit Price,Order Date,Shipped\n"
    "1001,Widget,North,10,2.50,2024-01-05,true\n"
    "1002,Gadget,South,3,10.00,2024-01-17,false\n"
    "1003,Widget,East,,2.50,2024-02-02,true\n"
    "1004,Gizmo,North,7,4.75,2024-02-20,\n"
    "1005,Gadget,West,1,10.00,2024-03-11,true\n"
).encode("utf-8")


def make_csv(rows: int, header: str = "id,value") -> bytes:
    lines = [header] + [f"{i},{i * 10}" for i in range(1, rows + 1)]
    return ("\n".join(lines) + "\n").encode("utf-8")


def make_xlsx(rows: list[list[object]]) -> bytes:
    workbook = Workbook()
    sheet = workbook.active
    for row in rows:
        sheet.append(row)
    buffer = io.BytesIO()
    workbook.save(buffer)
    return buffer.getvalue()


SALES_XLSX_ROWS: list[list[object]] = [
    ["Employee", "Department", "Salary", "Start Date", "Remote"],
    ["Ann", "Sales", 52000, datetime(2021, 3, 1), True],
    ["Ben", "IT", 61000.5, datetime(2019, 7, 15), False],
    ["Cara", "IT", 58000, datetime(2022, 1, 10), True],
]
