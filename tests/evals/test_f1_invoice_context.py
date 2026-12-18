"""Finding F1, end to end: invoice identifiers reach the model as text, never as numbers.

Fixed in 817009a (ISO 4217 currency codes only). The parser-level tests are in
tests/test_number_interpretation.py. This test follows the real upload, profile and
schema-context path the evaluation uses: the column the model is told about must be
text, with no numeric range, unit or "original" twin.
"""

from pathlib import Path

import pytest

from evals.workspace import Workspace, evaluation_settings


@pytest.fixture
def invoices(tmp_path: Path):
    workspace = Workspace(evaluation_settings(tmp_path))
    try:
        yield workspace.prepare("mixed_currency")
    finally:
        workspace.close()


def test_invoice_identifiers_reach_the_model_as_text(invoices) -> None:
    columns = {c["name"]: c for c in invoices.schema_context["columns"]}
    invoice = columns["invoice"]
    assert invoice["type"] == "text"
    assert not {"min", "max", "unit", "read_as", "original_of"} & set(invoice)
    assert set(invoice.get("sample_values", [])) <= {f"INV-{n}" for n in range(1, 7)}
    assert not any(c.get("original_of") == "invoice" for c in columns.values())


def test_invoice_column_is_not_restricted_and_has_no_ingestion_problem(invoices) -> None:
    assert "invoice" not in invoices.restricted
    assert invoices.ingestion_problems == []
