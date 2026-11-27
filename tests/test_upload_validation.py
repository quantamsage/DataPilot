"""Upload validation: size limits enforced while streaming, content sniffing,
Excel zip-bomb protection and shape limits."""

import io
import zipfile

import pytest

from app.services import file_parser
from app.services.file_parser import DatasetParseError, parse_upload
from tests.conftest import CSRFClient
from tests.helpers import SALES_XLSX_ROWS, make_csv, make_xlsx


def _upload(client: CSRFClient, filename: str, content: bytes):
    return client.post(
        "/datasets/upload", files={"file": (filename, content, "application/octet-stream")}, follow_redirects=False
    )


# ------------------------------------------------------------------ request size


def test_oversized_upload_rejected_before_parsing(auth_client: CSRFClient) -> None:
    big = b"a,b\n" + b"1,2\n" * 400_000  # ~1.6 MB; the test limit is 1 MB
    response = _upload(auth_client, "big.csv", big)
    assert response.status_code == 413
    assert "1 MB limit" in response.text
    assert "big" not in auth_client.get("/datasets").text


def test_oversized_upload_without_content_length_is_cut_off(app) -> None:
    """A chunked body with no Content-Length is counted while it streams."""
    from tests.conftest import register

    with CSRFClient(app) as client:
        register(client, "alice@example.com")
        token = client.csrf_token()

        def chunks():
            yield b"--x\r\nContent-Disposition: form-data; name=\"file\"; filename=\"big.csv\"\r\n\r\n"
            for _ in range(40):
                yield b"1,2\n" * 10_000  # 40 x 40 KB = 1.6 MB
            yield b"\r\n--x--\r\n"

        response = client.post(
            "/datasets/upload",
            content=chunks(),
            headers={"Content-Type": "multipart/form-data; boundary=x", "X-CSRF-Token": token},
            csrf=False,
        )
        assert response.status_code == 413


def test_ordinary_forms_have_a_small_body_limit(auth_client: CSRFClient) -> None:
    response = auth_client.post("/logout", data={"padding": "x" * (2 * 1024 * 1024)})
    assert response.status_code == 413


def test_upload_at_limit_is_accepted(auth_client: CSRFClient) -> None:
    content = make_csv(60_000)  # ~0.75 MB of ordinary rows
    assert 700_000 < len(content) < 1024 * 1024
    assert _upload(auth_client, "ok.csv", content).status_code == 303


# ------------------------------------------------------------------ content sniffing


@pytest.mark.parametrize(
    ("filename", "content", "message"),
    [
        ("data.csv", b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR", "binary"),
        ("data.csv", make_xlsx(SALES_XLSX_ROWS), "ZIP/Excel archive"),
        ("data.xlsx", b"name,value\nann,1\n", "not a valid .xlsx"),
        ("data.xlsx", b"PK\x03\x04 truncated garbage", "not a valid .xlsx"),
        ("data.exe", b"MZ\x90\x00", "Unsupported file type"),
        ("../../etc/passwd", b"root:x:0:0", "Unsupported file type"),
    ],
)
def test_content_must_match_extension(auth_client: CSRFClient, filename: str, content: bytes, message: str) -> None:
    response = _upload(auth_client, filename, content)
    assert response.status_code == 400
    assert message in response.text


def test_zip_without_workbook_rejected() -> None:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("readme.txt", "not a workbook")
    with pytest.raises(DatasetParseError, match="not a valid .xlsx"):
        parse_upload("x.xlsx", buffer.getvalue())


def test_xlsx_zip_bomb_rejected() -> None:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("xl/workbook.xml", "<workbook/>")
        archive.writestr("xl/worksheets/sheet1.xml", b"0" * (50 * 1024 * 1024))  # 50 MB of zeros
    content = buffer.getvalue()
    assert len(content) < 200_000  # tiny on the wire
    with pytest.raises(DatasetParseError, match="compressed suspiciously"):
        parse_upload("bomb.xlsx", content)


def test_xlsx_total_expansion_capped(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(file_parser, "MAX_XLSX_UNCOMPRESSED_BYTES", 1000)
    with pytest.raises(DatasetParseError, match="expands to more than"):
        parse_upload("staff.xlsx", make_xlsx(SALES_XLSX_ROWS))


def test_too_many_archive_entries_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(file_parser, "MAX_XLSX_ENTRIES", 3)
    with pytest.raises(DatasetParseError, match="too many internal parts"):
        parse_upload("staff.xlsx", make_xlsx(SALES_XLSX_ROWS))


# ------------------------------------------------------------------ shape limits


def test_row_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(file_parser, "MAX_ROWS", 10)
    with pytest.raises(DatasetParseError, match="rows; the maximum is 10"):
        parse_upload("x.csv", make_csv(11))


def test_cell_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(file_parser, "MAX_CELLS", 20)
    with pytest.raises(DatasetParseError, match="cells"):
        parse_upload("x.csv", make_csv(11))  # 11 rows x 2 columns


def test_huge_single_field_rejected() -> None:
    content = b"id,note\n1," + b"x" * 40_000 + b"\n"
    with pytest.raises(DatasetParseError, match="longer than 32,767 characters"):
        parse_upload("x.csv", content)


def test_parser_error_message_is_short() -> None:
    content = b'a,b\n"unterminated,' + b"x" * 5000
    try:
        parse_upload("x.csv", content)
    except DatasetParseError as exc:
        assert len(str(exc)) < 300
