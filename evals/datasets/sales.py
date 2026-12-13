"""Core analytics dataset: 240 seeded sales orders for 2024 (standard library only).

Modelled on the 240-row dataset in tests/test_analysis_correctness.py, but built
from typed records (``Decimal`` money, ``date`` dates) as design §3.3 requires,
with a percentage column and a sales channel added.
"""

import random
from datetime import date, timedelta
from decimal import Decimal
from typing import Any

PRODUCTS = {
    "Laptop": ("Electronics", Decimal("950.00")),
    "Phone": ("Electronics", Decimal("620.00")),
    "Monitor": ("Electronics", Decimal("230.00")),
    "Desk": ("Furniture", Decimal("310.00")),
    "Chair": ("Furniture", Decimal("145.00")),
}
REGIONS = ("North", "South", "East", "West")
CHANNELS = ("Online", "Retail")
PRICE_FACTORS = (Decimal("0.9"), Decimal("1.0"), Decimal("1.1"))
DISCOUNTS = (Decimal(0), Decimal(5), Decimal(10), Decimal(15))
CENT = Decimal("0.01")
ROWS = 240
SEED = 7


def records() -> list[dict[str, Any]]:
    rng = random.Random(SEED)
    out = []
    for i in range(ROWS):
        product = rng.choice(sorted(PRODUCTS))
        category, base = PRODUCTS[product]
        units = rng.randint(1, 11)
        unit_price = (base * rng.choice(PRICE_FACTORS)).quantize(CENT)
        rating = rng.randint(1, 5)
        out.append(
            {
                "order_id": 1001 + i,
                "order_date": date(2024, 1, 1) + timedelta(days=rng.randrange(366)),
                "product": product,
                "category": category,
                "region": rng.choice(REGIONS),
                "channel": rng.choice(CHANNELS),
                "units": units,
                "unit_price": unit_price,
                "discount_pct": rng.choice(DISCOUNTS),
                "revenue": units * unit_price,  # gross, before discount; exact in Decimal
                "returned": rng.random() < 0.08,
                "customer_rating": None if rng.random() < 0.15 else rating,
            }
        )
    return out


def dataset(Field: Any, Dataset: Any) -> Any:
    fields = (
        Field("order_id", "Order ID", "int"),
        Field("order_date", "Order Date", "date"),
        Field("product", "Product", "text"),
        Field("category", "Category", "text"),
        Field("region", "Region", "text"),
        Field("channel", "Channel", "text"),
        Field("units", "Units", "int"),
        Field("unit_price", "Unit Price", "decimal"),
        Field("discount_pct", "Discount Pct", "decimal", unit="%", render={"suffix": "%"}),
        Field("revenue", "Revenue", "decimal"),
        Field("returned", "Returned", "bool"),
        Field("customer_rating", "Customer Rating", "int"),
    )
    return Dataset(
        key="sales",
        filename="sales_2024.csv",
        fields=fields,
        records=tuple(records()),
        description="240 seeded 2024 sales orders: products, regions, channels, discounts, returns, ratings",
        declared={
            "order_id": {"detected_type": "integer"},
            "order_date": {"detected_type": "datetime"},
            "units": {"detected_type": "integer"},
            "unit_price": {"detected_type": "float"},
            "revenue": {"detected_type": "float"},
            "discount_pct": {"unit": "%", "restriction": None},
            "returned": {"detected_type": "boolean"},
            "customer_rating": {"detected_type": "integer"},
            "region": {"detected_type": "text", "restriction": None},
        },
    )
