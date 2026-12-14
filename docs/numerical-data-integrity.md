# Phase 2 design: numerical data integrity (DataPilot)

Status: implemented on `fix/numerical-data-integrity` (from main 1552885), 13 Dec 2026. Decisions approved by Judy on 13 Dec are marked **(approved)**. Code: `app/services/interpretation.py` (numbers, units, dates), `file_parser.py` (integration), `sql_restrictions.py` (enforcement), `legacy.py` (existing datasets).

**Principle:** when data interpretation is uncertain, acknowledge the uncertainty explicitly instead of producing a confidently incorrect answer. Target: zero silent misinterpretations across the tested scenarios (not a guarantee for every possible spreadsheet).

## 1. The bug today

`detect_and_convert` (file_parser.py) converts a column to a number only if `pandas.to_numeric` accepts every value. Anything formatted (`1,200`, `$340.50`, `10%`, `1,50`) becomes TEXT, and SQLite then reads text by its numeric prefix: `SUM('1,200','3,450','10,000') = 14`, `ORDER BY` sorts alphabetically. Dates in `d/m/Y` or `m/d/Y` form are parsed month-first by pandas without saying so.

## 2. One rule for every column

A column is converted only if **every non-missing value** is read the same way under **one** interpretation that the column itself proves. Otherwise the column stays text, gets a recorded reason, and the SQL validator refuses arithmetic on it. Nothing depends on the server's locale; interpretation is decided per column, never value by value.

### 2.1 Numbers

Each value is split into sign (`-`, `+`, `−`, or accounting parentheses), unit (prefix or suffix) and a numeric body.

| Body | Example | Reading |
|---|---|---|
| plain digits | `1200` | compatible with both conventions |
| one `.`, not exactly 3 digits after it, or integer part 0 or 4+ digits | `12.5`, `0.125`, `1234.567` | decimal point |
| one `,`, not exactly 3 digits after it, or integer part 0 or 4+ digits | `12,5`, `1,50`, `0,125` | decimal comma |
| one `.` or `,` with 1-3 digits before (not starting with 0) and exactly 3 after | `1,234`, `1.234` | **ambiguous**: 1234 or 1.234 |
| repeated grouping, optional other-mark decimal | `1,234,567`, `1.234.567,89`, `1,234.56` | unambiguous |
| space, no-break space or apostrophe grouping | `1 234,5`, `1'234.56` | unambiguous |
| anything else (`1,23,456`, `12..5`, letters) | | not a number |

Column decision: intersect the conventions every value allows.
- one convention left: convert;
- none left (`1,5` with `1,234.56`): **contradictory**, stay text, flagged;
- both left and some value reads differently under them (`1,234`, `3,450`, `10,000` alone): **ambiguous**, stay text, flagged.

Accounting negatives follow the same rule: `(1,200)` is still ambiguous without supporting evidence **(approved requirement)**.

Integers are values written without a fractional part or exponent; `4.0` and `3e2` stay decimal numbers, as before. A column that is at least half numbers but not entirely is kept as text (`mixed_numbers_and_text`), and so is one whose values mostly start like numbers in a format that is not interpreted (`5 kg`, `1,23,456`: `unrecognised_number_format`), because SQLite would read them by numeric prefix.

### 2.2 Units, currencies, percentages
- Units are recorded **as written**: `$` stays `$`, never assumed to be USD **(approved)**. Recognised: any currency symbol (Unicode Sc), recognised ISO 4217 uppercase codes (`USD`, `KES`; pinned iso-codes 4.18.0 snapshot, excluding XXX and XTS), a short list of written forms (`KSh`, `Ksh`, `Sh`, `Rs`, `kr`, ...), and `%`.
- One unit on every value: converted, unit stored on the column.
- Mixed units, or a unit on some values and not others: stay text, flagged; arithmetic refused (mixed currencies cannot be added).
- **Percentages (approved):** `10%` is stored as `10` with unit `%` (0-100 scale). The AI is told: to apply a percentage divide by 100 (10% of 500 = 500 × 10 / 100); the difference between two percentages is in percentage points; a relative change is (new − old) / old × 100.

### 2.3 Identifiers
Values with leading zeros (`007`, ZIP codes; only in columns without a unit) and integers too long for 64 bits stay text, unchanged, as before. Arithmetic on them is refused; sorting, MIN/MAX and exact matching stay allowed.

### 2.4 Precision
- Values are parsed with `Decimal`, never `float`, until storage.
- Integral columns are stored as SQLite INTEGER (exact).
- Non-integral columns are stored as REAL only if every value survives the round trip `Decimal -> float -> shortest repr -> Decimal` unchanged; otherwise the column stays text and is flagged ("too many digits to store exactly"). Ingestion never rounds silently.
- Missing values stay NULL; zeros and negatives are kept.
- Trade-off (documented, not changed): SQLite has no decimal type, so arithmetic on REAL columns is IEEE double (`0.1 + 0.2 = 0.30000000000000004`). Integers are exact. The results table already displays at most 4 decimals (2 above 1,000).

### 2.5 Dates (approved: in scope)
- `YYYY-MM-DD` (also `/` or `.`), optional time: year-month-day, unambiguous.
- `a/b/YYYY` (also `-` or `.`): `a > 12` proves day-first, `b > 12` proves month-first. The column must agree; if no value proves the order and some value reads differently (`01/02/2025`), the column stays text, flagged.
- Two-digit years are not interpreted (century unknown): text, flagged.
- Every date is validated (`31/02/2024`, `29/02/2023` are invalid; `29/02/2024` is valid). One invalid value keeps the column as text, flagged.
- ISO and day/month forms mixed in one column: text, flagged.
- Excel cells that are real dates or numbers are typed by Excel and are not re-interpreted.

### 2.6 Telling the format instead of guessing
Some columns are genuinely ambiguous: `1,200`, `3,450`, `10,000` reads as 14,650 in one convention and 14.65 in the other. Rather than guess, the upload form gets two optional fields: **Number format** (auto, `1,234.56`, `1.234,56`) and **Date order** (auto, day first, month first). A declared format resolves ambiguity; a value that contradicts it still flags the column. Default is auto (detect only what the data proves). This is how the original 14,650 regression is met without guessing.

### 2.7 Original values are kept
When a converted value differs from its original text (separators, unit, parentheses, non-ISO date), the original text is stored in a companion column `<name>_original` and linked in the column metadata. The AI can show it but not compute with it.

## 3. Metadata
`dataset_columns` gains two nullable columns (added automatically by the existing `add_missing_columns`, no migration tool needed):
- `unit` (text): `%`, `$`, `KSh`, ...
- `interpretation` (JSON): `status` (`converted`, `text`, `flagged`, `identifier`, `original`), the rule applied (e.g. decimal comma, grouping `.`; or date order), `reason` for flags, `restriction` (`strict` or `identifier`), link to/from the `_original` column, counts.

## 4. SQL enforcement (approved: in the validator, not just the prompt)
Restricted columns come from the metadata. The validator walks the parsed query and allows a restricted column only in these places:

| Allowed | Example |
|---|---|
| projection (also via `LOWER`/`UPPER`/`TRIM`/`COALESCE`, `CASE` results, aliases) | `SELECT revenue` |
| grouping, window partitioning | `GROUP BY revenue` |
| `COUNT(col)`, `COUNT(DISTINCT col)` | |
| exact text matching against string literals, NULL or another restricted column | `revenue = '1,200'`, `IN ('a','b')`, `LIKE '%k'`, `GLOB`, `IS NULL`, `CASE revenue WHEN '1,200'` |
| identifiers only: `ORDER BY`, `MIN`, `MAX` | |

Everything else is rejected with a message the user can read: arithmetic, unary minus, casts, every other function (SUM, AVG, TOTAL, ROUND, REPLACE, SUBSTR, printf, date functions...), numeric literals in comparisons, `<`, `>`, `BETWEEN`, sorting, MIN/MAX (strict columns).

Bypasses covered: aliases (`revenue AS r` then `SUM(r)`), CTE column lists (`WITH t(x) AS ...`), `SELECT *` relayed through sub-queries and CTEs, scalar sub-queries (`(SELECT revenue ...) + 1`), `ORDER BY 2` (and any ordinal behind `*`), `CASE`/`IIF`/`COALESCE` results inside aggregates, string-function wrappers inside aggregates, window `ORDER BY`, unions, joins. Restrictions follow the *value*: `COUNT(revenue) AS n` makes `n` an ordinary number. Tainting is propagated to a fixed point, by name, conservatively (an unrelated column with the same name is also blocked). An unnamed expression over a restricted column inside a sub-query must be aliased.

The refusal message says what is still allowed. It is sent back to the AI for its correction attempt; if no safe query results, the user sees the refusal instead of an answer.

## 5. Existing datasets (approved: no automatic migration)
Verified first: the stored tables are still vulnerable (`SUM` over a legacy `1,200` text column still returns 14). Datasets uploaded before this change have `interpretation = NULL`. Their tables are never modified. On first use (before profiling), each column gets an interpretation record, `status: "legacy"` (metadata only):
- a text column whose values look numeric (the original bug) is restricted (`legacy_text_numbers`, high severity) with the message that calculations are blocked until the file is re-uploaded; codes with leading zeros are restricted as identifiers;
- legacy `datetime` columns cannot be re-checked (the original text was not kept), so they get a visible `legacy_dates` notice recommending re-upload if the file did not use year-month-day dates;
- the dataset, analysis and quality pages show a "Re-upload needed for calculations" notice naming the columns;
- if classification fails, the validator treats every unclassified text column as restricted.

## 6. Transparency
- Dataset page: each column shows its unit and how it was read ("decimal point, “,” grouping, unit $"; where the uploaded text is kept), or why it stayed text. Dataset and analysis pages show a notice when columns were kept as text.
- Data quality page: findings for ambiguous, contradictory, mixed-unit, too-precise, ambiguous-date, invalid-date and legacy columns, each with the recommended fix (declare the format, use one unit, re-upload).
- AI prompt: units, percentage scale, and the list of restricted columns with what is still allowed. The explanation prompt also receives units.
- Analysis results: numeric cells carry the exact stored value as a tooltip (the table display rounds).

## 7. Tests (written first)
- Table-driven cases for every row above, each with the expected outcome (value, or text + reason).
- Property tests: random Decimals formatted in every supported convention parse back exactly; ambiguous renderings are never converted without a declaration.
- SQL bypass suite (allowed and rejected queries).
- Regressions: declared format `1,234.56` -> SUM exactly 14650 and correct numeric order; the same values undeclared -> flagged, arithmetic refused (never 14, never 14.65); percentages 10% of 500 = 50, 10% -> 15% is 5 points / 50%.
- Missing, zero, negative values; date validity (leap years, 31/02); identifiers.
- Existing suite unchanged (432 tests), Python 3.11, 3.12, 3.13; pip-audit clean.

## 8. Commits on the branch
1. parsing: number interpretation (with tests)
2. dates: date interpretation (with tests)
3. storage and metadata: units, interpretation, original values, upload declarations
4. SQL: restricted-column enforcement (with bypass tests)
5. legacy datasets, AI prompt and UI transparency
6. regression suite and acceptance tests

## 9. Known limitations
- Excel cells formatted as percentages arrive as fractions (0.1) from the workbook and carry no `%` unit.
- Indian grouping (`1,23,456`) and units such as `kg` are not interpreted (text, flagged where numeric-looking).
- REAL arithmetic is IEEE double (see 2.4).
- Whether a real model follows the percentage and restriction guidance is measured in Phase 3; Phase 2 enforces what can be enforced in code. Percentage tests check storage, the SQL arithmetic and the prompt text, not model behaviour.
- Restrictions are tracked by name, so a valid query can be refused when an unrelated column or alias shares a restricted name, and a restricted column cannot be compared with an ordinary text column.
- Restricted columns cannot be sorted even when the text order would be meaningful (strict columns only).
- Legacy datasets: numeric precision already lost by the old parser (more than about 15 significant digits) cannot be detected, and legacy dates cannot be re-checked; both need a re-upload.
- Time zones (`2024-01-05T10:00Z`) and fractional seconds beyond microseconds are not interpreted (text).

### Phase 3 correction (F1)

Unknown three-letter prefixes such as `INV-1` remain text. The frozen benchmark retains its historical F1 deviation declaration and fingerprint; current ingestion is expected to match the declared text type. The registry snapshot is intentionally static and may require future updates.
