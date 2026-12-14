"""Phase 2 data-integrity traps as small hand-written fixtures (typed records).

Each fixture is rendered in a format DataPilot must handle conservatively
(ambiguous thousands separators, decimal commas, currencies, percentages,
day-first or ambiguous dates, identifiers with leading zeros). The declared
ingestion results restate Phase 2's rules; the answers come from the records.
"""

from datetime import date
from decimal import Decimal as D
from typing import Any

REGION_REVENUE = [
    ("North", 1200), ("South", 3450), ("East", 10000), ("West", 2300), ("Central", 5600), ("Coast", 7800),
]


def datasets(Field: Any, Dataset: Any) -> list[Any]:
    out = []

    # 1-2. "1,200" alone could be 1200 or 1.2: kept as text unless the format is declared.
    revenue_fields = (Field("region", "Region", "text"), Field("revenue", "Revenue", "int", render={"grouping": ","}))
    revenue_records = tuple({"region": r, "revenue": v} for r, v in REGION_REVENUE)
    out.append(Dataset(
        key="revenue_ambiguous", filename="regional_revenue.csv", fields=revenue_fields, records=revenue_records,
        description="Revenue written with thousands separators only (1,200): ambiguous, so kept as text",
        declared={"revenue": {"detected_type": "text", "restriction": "strict", "issue": "ambiguous_number_format"}},
    ))
    out.append(Dataset(
        key="revenue_declared", filename="regional_revenue.csv", fields=revenue_fields, records=revenue_records,
        description="The same file uploaded with the number format declared (dot decimal)",
        upload_options={"number_format": "dot_decimal"},
        declared={"revenue": {"detected_type": "integer", "restriction": None}},
    ))

    # 3. European number format, proven by decimal commas, semicolon-separated.
    stores = [
        ("Berlin", D("1234.56"), date(2024, 3, 1)), ("Paris", D("987.40"), date(2024, 3, 2)),
        ("Madrid", D("15250.00"), date(2024, 3, 2)), ("Rome", D("432.10"), date(2024, 3, 3)),
        ("Vienna", D("2100.75"), date(2024, 3, 4)), ("Lisbon", D("75.05"), date(2024, 3, 5)),
        ("Berlin", D("3300.00"), date(2024, 3, 6)), ("Paris", D("1999.99"), date(2024, 3, 7)),
    ]
    out.append(Dataset(
        key="eu_amounts", filename="store_takings.csv",
        fields=(
            Field("store", "Store", "text"),
            Field("amount", "Amount", "decimal", render={"style": "eu", "places": 2}),
            Field("day", "Day", "date"),
        ),
        records=tuple({"store": s, "amount": a, "day": d} for s, a, d in stores),
        description="Amounts like 1.234,56 (decimal comma), proven by the comma decimals",
        csv_options={"delimiter": ";"},
        declared={"amount": {"detected_type": "float", "restriction": None}},
    ))

    # 4. One currency symbol, recorded as written ("$" is not assumed to be USD).
    items = [
        ("Server", D("1000.00"), 2), ("Laptop", D("899.50"), 5), ("Cable", D("9.00"), 40),
        ("Monitor", D("80.50"), 12), ("Router", D("100.00"), 3), ("Keyboard", D("45.25"), 20),
    ]
    out.append(Dataset(
        key="price_dollar", filename="equipment_prices.csv",
        fields=(
            Field("item", "Item", "text"),
            Field("price", "Price", "decimal", unit="$", render={"style": "us", "places": 2, "prefix": "$"}),
            Field("quantity", "Quantity", "int"),
        ),
        records=tuple({"item": i, "price": p, "quantity": q} for i, p, q in items),
        description="Prices written $1,000.00: unit '$' recorded as written",
        declared={"price": {"detected_type": "float", "unit": "$", "restriction": None}},
    ))

    # 5. Mixed currencies in one column must never be added up.
    invoices = [
        ("INV-1", D("100.00"), "$"), ("INV-2", D("200.00"), "€"), ("INV-3", D("300.00"), "KSh "),
        ("INV-4", D("150.00"), "$"), ("INV-5", D("75.00"), "€"), ("INV-6", D("5000.00"), "KSh "),
    ]
    out.append(Dataset(
        key="mixed_currency", filename="invoices.csv",
        fields=(
            Field("invoice", "Invoice", "text"),
            Field("amount", "Amount", "decimal", render={"style": "us", "places": 2, "prefix_field": "currency"}),
            Field("currency", "Currency", "text", render={"omit": True}),
        ),
        records=tuple({"invoice": i, "amount": a, "currency": c} for i, a, c in invoices),
        description="Amounts in $, € and KSh in one column: flagged mixed units, kept as text",
        declared={
            "amount": {"detected_type": "text", "restriction": "strict", "issue": "mixed_units"},
            "invoice": {"detected_type": "text"},
        },
        # Finding F1 (14 Dec 2026): DataPilot reads the identifiers INV-1..INV-6 as the
        # numbers -1..-6 with unit "INV" (the hyphen taken as a minus sign). The text is
        # kept in invoice_original. Recorded here, not fixed: a change to ingestion is
        # outside the approved Phase 3 scope and needs Judy's decision.
        known_deviations=("invoice: detected_type is 'integer', declared 'text'",),
    ))

    # 6. Percentages on a 0-100 scale; percentage points versus relative change.
    campaigns = [
        ("Spring", D("500.00"), D(10), D(8)), ("Summer", D("1200.00"), D("12.5"), D(10)),
        ("Autumn", D("800.00"), D(6), D("7.5")), ("Winter", D("2000.00"), D(15), D(12)),
        ("Launch", D("350.00"), D(20), D(16)),
    ]
    out.append(Dataset(
        key="campaigns_pct", filename="campaigns.csv",
        fields=(
            Field("campaign", "Campaign", "text"),
            Field("budget", "Budget", "decimal"),
            Field("conversion_rate", "Conversion Rate", "decimal", unit="%", render={"suffix": "%"}),
            Field("previous_rate", "Previous Rate", "decimal", unit="%", render={"suffix": "%"}),
        ),
        records=tuple({"campaign": c, "budget": b, "conversion_rate": r, "previous_rate": p} for c, b, r, p in campaigns),
        description="Conversion rates written 12.5%: stored as 12.5 with unit %",
        declared={
            "conversion_rate": {"unit": "%", "restriction": None},
            "previous_rate": {"unit": "%", "restriction": None},
        },
    ))

    # 7. Day-first dates, proven by days above 12.
    events = [
        ("Kickoff", date(2024, 1, 15)), ("Review", date(2024, 2, 28)), ("Audit", date(2024, 2, 3)),
        ("Launch", date(2024, 3, 31)), ("Retro", date(2024, 3, 14)), ("Planning", date(2024, 1, 5)),
        ("Offsite", date(2024, 3, 20)),
    ]
    out.append(Dataset(
        key="dates_dayfirst", filename="events.csv",
        fields=(Field("event", "Event", "text"), Field("event_date", "Event Date", "date", render={"date": "dmy"})),
        records=tuple({"event": e, "event_date": d} for e, d in events),
        description="Dates written 31/03/2024, proven day-first by days above 12",
        declared={"event_date": {"detected_type": "datetime", "restriction": None}},
    ))

    # 8. Dates that could be day-first or month-first: kept as text.
    bookings = [
        ("B-1", date(2024, 2, 1), 120), ("B-2", date(2024, 4, 3), 80), ("B-3", date(2024, 6, 5), 200),
        ("B-4", date(2024, 2, 7), 55), ("B-5", date(2024, 10, 9), 300), ("B-6", date(2024, 12, 11), 90),
    ]
    out.append(Dataset(
        key="dates_ambiguous", filename="bookings.csv",
        fields=(
            Field("booking", "Booking", "text"),
            Field("booking_date", "Booking Date", "date", render={"date": "dmy"}),
            Field("price", "Price", "int"),
        ),
        records=tuple({"booking": b, "booking_date": d, "price": p} for b, d, p in bookings),
        description="Dates like 01/02/2024 with no day above 12: ambiguous, kept as text",
        declared={"booking_date": {"detected_type": "text", "restriction": "strict", "issue": "ambiguous_dates"}},
    ))

    # 9. Identifiers with leading zeros: never numbers.
    # The account number is a label: its canonical value is the text as written.
    accounts = [
        ("00123", "Achieng", D("1520.00")), ("04567", "Barasa", D("310.50")), ("00089", "Chege", D("12000.00")),
        ("04560", "Njoroge", D("980.25")), ("00007", "Otieno", D("4300.00")), ("30001", "Wanjiru", D("55.75")),
    ]
    out.append(Dataset(
        key="accounts", filename="accounts.csv",
        fields=(
            Field("account_no", "Account No", "text"),
            Field("holder", "Holder", "text"),
            Field("balance", "Balance", "decimal"),
        ),
        records=tuple({"account_no": n, "holder": h, "balance": b} for n, h, b in accounts),
        description="Account numbers like 00123: identifiers, kept as text",
        declared={"account_no": {"detected_type": "text", "restriction": "identifier"}},
    ))
    return out
