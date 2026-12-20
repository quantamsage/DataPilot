# DataPilot

[![CI](https://github.com/quantamsage/DataPilot/actions/workflows/ci.yml/badge.svg)](https://github.com/quantamsage/DataPilot/actions/workflows/ci.yml)
[![Security](https://github.com/quantamsage/DataPilot/actions/workflows/security.yml/badge.svg)](https://github.com/quantamsage/DataPilot/actions/workflows/security.yml)

An AI-powered data analysis platform. Upload CSV and Excel files, explore and
profile them, check their data quality, and ask questions about them in plain
English. DataPilot writes and runs the SQL, explains the real results and
draws a chart when one helps.

**Status: complete** (all five development phases).

## Screenshots

Captured from the running app with the bundled `samples/sales.csv` dataset.

![Dashboard listing two uploaded datasets with dataset and record counts](docs/screenshots/dashboard.png)
*Dashboard: your datasets at a glance.*

![Dataset overview with row, column, missing-cell and duplicate counts, a data quality summary and the detected column types](docs/screenshots/dataset.png)
*Dataset overview: profile summary, quality findings and detected column types.*

![Data Quality page with severity counts and findings for duplicate records, missing values and stray whitespace, each with a recommendation](docs/screenshots/quality.png)
*Data Quality: each finding with its severity, statistics and a recommendation.*

![Ask AI page answering "Which product generated the most revenue?" with an explanation, bar chart, result table and the SQL that ran](docs/screenshots/analysis.png)
*Ask AI: a plain-English question answered with real query results, a chart and the SQL.*

![Answer to "What was the revenue per month?" with a line chart of monthly revenue for 2025](docs/screenshots/analysis-monthly.png)
*A time-series question gets a line chart in chronological order.*

<img src="docs/screenshots/analysis-mobile.png" width="300" alt="Ask AI page on a phone-width screen, with the question form, explanation, bar chart and result table stacked in one column">

*The same page at phone width (390px).*

## Features

**Accounts**
- Registration, login and logout. Each user only ever sees their own datasets,
  analyses and history.

**Datasets**
- Upload CSV (encoding and `, ; tab |` delimiter detection) or Excel `.xlsx` (first sheet).
- Column names are cleaned into SQL-safe `snake_case`, and the original headers are kept.
- Column types are detected conservatively: integer, float, boolean, datetime, text.
  A column is converted only when every value reads one way. `1,234.56`, `1.234,56`,
  `1 234,5`, `$5.25`, `10%` and `31/12/2024` are read when the column proves the
  convention; `1,200` or `01/02/2024` alone could mean two things, so such a column is
  kept as text and flagged instead of guessed. The upload form can declare the number
  format and date order. Units are recorded as written (`$` is not assumed to be USD),
  percentages are stored on a 0–100 scale, and the uploaded text of every converted
  value is kept in a `<column>_original` column. See
  [docs/numerical-data-integrity.md](docs/numerical-data-integrity.md).
- Each upload is stored in its own isolated SQLite table.
- Dashboard, dataset list, metadata and column view, paginated preview, deletion.

**Profiling and data quality** — deterministic Pandas code, no AI, data never modified
- Every upload is profiled: record and column counts, missing values per column,
  duplicate rows, numeric statistics (mean, std, min, quartiles, max), date ranges,
  true/false counts, unique counts and top values.
- The Data Quality page lists each finding with a severity, the affected columns,
  the supporting statistics, an explanation and a recommendation:

  | Check | Rule |
  | --- | --- |
  | Missing values | Severity by share of rows: ≥ 50% high, ≥ 5% medium, otherwise low |
  | Empty column | Every value missing |
  | Duplicate records | Exact copies of an earlier row (≥ 10% of rows is high) |
  | Outliers | Outside 1.5 × IQR, for numeric columns with at least 8 values |
  | Mixed numbers and text | Text column where ≥ 50% of values are numeric |
  | Formatted numbers | Thousands separators, currency symbols or `%` |
  | Inconsistent dates | Mostly-date text column with invalid or differently formatted entries |
  | Ambiguous or contradictory formats | Number format or date order the column does not prove, or values that disagree |
  | Mixed units | Different currencies or units in one column, or a unit on some values only |
  | Invalid dates | Dates that do not exist (31/02, 29/02 in a non-leap year), two-digit years |
  | Too precise | More digits than a number can store exactly (kept as text, not rounded) |
  | Re-upload needed | Older upload whose text looks numeric: calculations blocked |
  | Whitespace | Values with leading or trailing spaces |
  | Inconsistent capitalisation | Categories differing only by case (`North` / `north`) |
  | Constant column | Only one distinct value |
  | Identifier / high cardinality | Unique per row (ID-like), or ≥ 90% unique free text |

**AI analyst** (`Ask AI` tab on each dataset)
1. You ask a question, e.g. *"Which product generated the most revenue?"*
2. Claude receives the question and a description of **this dataset only** (column
   names, types, profile summaries). It returns one SQL query, or says the
   question can't be answered from these columns.
3. DataPilot validates the SQL and runs it itself on a read-only connection.
4. A rejected or failing query goes back to the AI with the error, at most
   `AI_MAX_CORRECTIONS` times (default 2).
5. The real result rows go to the AI for a short explanation. If the query
   failed, DataPilot reports that itself instead of asking the AI to describe
   results that don't exist.
6. The page shows the question, explanation, chart, result table and expandable
   SQL. Every question is kept in the dataset's history.

All numbers come from SQLite; the AI never sees the database. Without an API key,
everything else works and the Ask AI tab explains how to enable it.

**Charts**
- The AI may *suggest* a bar, line or pie chart (type, label column, 1–3 value
  columns, title). It never writes chart code.
- `services/chart_builder.py` checks the suggestion against the actual results:
  - **bar:** 2–50 rows;
  - **line:** date, period or numeric labels in chronological order, 2–500 rows;
  - **pie:** 3–6 non-negative parts of one whole.
- If the suggestion doesn't fit, a simple rule picks a bar or line chart, or no chart.
- Charts are drawn with a vendored Chart.js 4.4.1 (no CDN) from JSON data. Each
  has a text alternative, and the table always holds every value.

## Getting started

Requires Python 3.11+ (CI runs the test suite on 3.11, 3.12 and 3.13).

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env
```

Set `SECRET_KEY` in `.env`:

```bash
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

Without one, a random key is generated at startup and everyone is logged out
whenever the server restarts.

Then start the app:

```bash
uvicorn app.main:create_app --factory
```

Open http://127.0.0.1:8000, create an account and upload a file. Databases are
created under `data/` on first start.

### Demo data

`samples/` contains two deterministic datasets:

- `sales.csv` — 241 orders across 2025: products, regions, channels, units,
  prices, discounts and revenue. It has deliberately planted problems for the
  Data Quality page: missing values, a duplicate row, an outlier and stray
  whitespace.
- `employees.xlsx` — 60 employees with text, integer, date and boolean columns.

Questions to try on `sales.csv`: *"What was the total revenue by product?"*,
*"What was the revenue per month?"*, *"What share of orders came from each channel?"*

### Enabling the AI analyst

Put an Anthropic API key in `.env` (`ANTHROPIC_API_KEY=...`) and restart. The
default model is `claude-opus-5-5` with `AI_EFFORT=low`; both are configurable.
Requests use structured JSON output and the API's server-side refusal fallback
(if a safety classifier declines, the API may answer with a recommended fallback
model). Set `AI_SERVER_FALLBACK=false` to require every answer from the configured model.

## Configuration

Settings come from environment variables or `.env` (see `.env.example`).

| Variable | Default | Purpose |
| --- | --- | --- |
| `SECRET_KEY` | random per start | Signs session cookies. **Set it** so logins survive restarts |
| `APP_DATABASE_PATH` | `data/app.db` | Users, sessions, dataset metadata, history |
| `DATASETS_DATABASE_PATH` | `data/datasets.db` | Uploaded dataset tables |
| `MAX_UPLOAD_SIZE_MB` | `20` | Upload size limit (enforced while the body streams) |
| `PREVIEW_PAGE_SIZE` | `50` | Rows per preview page |
| `SESSION_HTTPS_ONLY` | `false` | Mark the session cookie `Secure` (set `true` behind HTTPS) |
| `SESSION_TTL_HOURS` | `12` | How long a login lasts |
| `LOGIN_MAX_FAILURES_PER_ACCOUNT` | `5` | Failed logins allowed per account per window |
| `LOGIN_MAX_FAILURES_PER_ADDRESS` | `20` | Failed logins allowed per client address per window |
| `LOGIN_WINDOW_MINUTES` | `15` | Throttling window |
| `REGISTRATIONS_PER_ADDRESS_PER_HOUR` | `10` | New accounts allowed per client address |
| `ANTHROPIC_API_KEY` | empty | Enables the AI analyst; empty = feature off |
| `ANTHROPIC_MODEL` | `claude-opus-5-5` | Model for SQL and explanations |
| `AI_EFFORT` | `low` | `low`, `medium`, `high`, `xhigh` or `max` |
| `AI_MAX_TOKENS` | `16000` | Output token limit per AI request |
| `AI_TIMEOUT_SECONDS` | `60` | Timeout per AI request |
| `AI_SERVER_FALLBACK` | `true` | Allow the API's server-side refusal fallback to another model; `false` sends neither the fallback beta nor `fallbacks` |
| `AI_MAX_CORRECTIONS` | `2` | Correction attempts for a rejected or failed query (0–5) |
| `AI_EXPLANATION_ROWS` | `50` | Result rows included in the explanation request |
| `QUERY_MAX_ROWS` | `500` | Maximum rows a query may return |
| `QUERY_TIMEOUT_SECONDS` | `5` | Queries running longer are stopped |
| `MAX_QUESTION_LENGTH` | `1000` | Maximum question length |

## Architecture

```
app/
  main.py              App factory: settings, databases, middleware, routers, error handlers
  config.py            Settings (pydantic-settings)
  database.py          SQLite engines, session factory, additive column upgrades
  models.py            User, UserSession, Dataset, DatasetColumn, DataProfile, AnalysisHistory
  csrf.py              Session-bound CSRF tokens (application-wide dependency)
  body_limit.py        Streaming request-size limits (ASGI middleware)
  security_headers.py  CSP and other response headers
  security.py          bcrypt password hashing
  dependencies.py      DB session, current user, settings, rate limiters
  web.py               Template rendering, flash messages, filters
  routers/             Thin HTTP handlers: auth, dashboard, datasets, analysis
  services/
    auth_service.py      Registration, authentication, server-side sessions
    rate_limit.py        Sliding-window login and registration throttling
    file_parser.py       CSV/Excel validation and reading, column naming, type detection
    interpretation.py    How a column is read: numbers, units, dates; or why it stays text
    legacy.py            Interpretation records for datasets uploaded before Phase 2
    dataset_storage.py   Create, read and drop the per-dataset tables
    dataset_service.py   Upload orchestration, ownership checks, preview, deletion
    profiling.py         Pandas profiling
    data_quality.py      Deterministic quality checks
    profile_service.py   Stored profiles and lazy re-profiling
    ai_provider.py       AIProvider interface + Anthropic implementation
    sql_validator.py     Parser-based validation of AI-generated SQL
    sql_restrictions.py  No arithmetic, numeric comparison or sorting on unconfirmed text
    query_executor.py    Read-only, single-table, time- and row-limited execution
    analysis_pipeline.py Prompts; question -> SQL -> results -> explanation; corrections
    analysis_service.py  Runs questions for a user's dataset and stores history
    chart_builder.py     Validates chart suggestions and builds chart specs
  templates/           Jinja2 templates (no inline scripts or styles)
  static/              CSS; js/app.js (confirmations, loading states), js/charts.js,
                       js/vendor/ (Chart.js 4.4.1, MIT)
samples/               Demo datasets
tests/                 pytest suite
```

Route handlers only parse input and render output; business logic lives in
services. The AI provider sits behind an interface, so another provider can be
added without touching the pipeline.

### Dataset storage

There are **two SQLite files**:

- `app.db` holds users, sessions, dataset and column metadata, profiles and analysis history.
- `datasets.db` holds one table per upload.

Table names are generated by the app as `ds_<32 hex chars>`, never taken from user
input, and re-validated before use in SQL. Because uploaded data lives in its own
file, the query connection can be given the dataset tables without the `users`
table being reachable at all.

| Detected type | SQLite type | Notes |
| --- | --- | --- |
| integer | INTEGER | Values with leading zeros (`007`) stay text |
| float | REAL | Only if every value is stored exactly; otherwise kept as text |
| boolean | INTEGER | `true`/`false` stored as 1/0 |
| datetime | TEXT | ISO-8601, usable with SQLite date functions |
| text | TEXT | Stored exactly as uploaded |

Empty cells and the placeholders `NA`, `N/A`, `NaN`, `null` and `None` are stored as
NULL, and fully empty rows are skipped. When a value is converted from formatted text
(`$1,200.50` to 1200.5, `31/12/2024` to `2024-12-31`), the text is kept unchanged in a
`<column>_original` column. Each column's unit and how it was read are stored with
its metadata.

Columns kept as text because their format could not be confirmed are restricted in
SQL: they can be selected, counted, grouped and matched against exact text, but the
validator refuses arithmetic, casts, numeric comparisons and sorting on them,
including through aliases, sub-queries and CTEs.

## Security model

### Authentication and sessions
- Passwords are hashed with bcrypt. They must be 8+ characters and at most 72 bytes,
  so nothing is silently truncated. Login does the same work for unknown emails,
  so timing doesn't reveal which accounts exist.
- The signed session cookie holds a random token. Only its SHA-256 hash is stored
  in `user_sessions`, with an expiry. Logout deletes the row, so a copied cookie
  stops working immediately.
- Every login creates a new session and a new CSRF token, and revokes the
  previous session (no session fixation). Cookies are `HttpOnly`, `SameSite=Lax`,
  and `Secure` when `SESSION_HTTPS_ONLY=true`.
- Failed logins are throttled per account and per client address. While
  throttled, even the correct password is refused until the window passes.
  Registrations per address are limited too.

### Authorization
- Every dataset, quality, analysis and history route loads the dataset through one
  ownership-checked query. Other users' datasets return 404, never 403, so their
  existence isn't revealed.
- The test suite generates its login, CSRF and ownership checks from the app's
  route table, so a new route can't be added without being covered.

### CSRF
- Every POST must carry the session's token, in a hidden form field or the
  `X-CSRF-Token` header. Tokens are compared in constant time.
- Requests whose `Origin`/`Referer` names another host are rejected even with a
  valid token.
- The check is an application-wide dependency, so no route can forget it.

### Uploads
- Size limits are enforced by middleware while the body streams, before Starlette
  spools anything to disk. Uploads get `MAX_UPLOAD_SIZE_MB`; ordinary forms get 1 MB.
- Content must match the extension. A CSV must be text (no NUL bytes, not a ZIP),
  and an `.xlsx` must be a real workbook archive.
- Excel archives are checked for total expanded size (200 MB), entry count and
  compression ratio before openpyxl unpacks them, which stops zip bombs.
- Limits: 500 columns, 1,000,000 rows, 5,000,000 cells, 32,767 characters per value.
- Filenames are reduced to their final component and never used as paths.

### SQL layer
The AI's SQL is untrusted. It must pass two independent layers, and either alone
keeps queries inside the selected dataset:

1. **Validation (`sql_validator.py`, sqlglot parser).**
   - Exactly one `SELECT` (CTEs and `UNION` allowed). No DML, DDL, `PRAGMA`,
     `ATTACH`/`DETACH`, `VACUUM` or transactions anywhere in the tree.
   - Every table must be `dataset` or a CTE in the same query.
   - No table-valued functions, and no file, extension or internal functions.
   - The SQL that runs is regenerated from the parsed tree.
2. **Execution (`query_executor.py`).**
   - `datasets.db` is opened read-only (`mode=ro`, `query_only`).
   - A SQLite authorizer allows only reads of the one selected table.
   - Queries are stopped after `QUERY_TIMEOUT_SECONDS`, and results are capped at
     `QUERY_MAX_ROWS`.
   - Error messages never reveal internal table names.

### Prompt injection
Questions, sample values and result rows are JSON-encoded inside tagged prompt
sections with `<` and `>` escaped, so dataset content can't close a section or
pose as instructions. The system prompt tells the model to treat it as data.
Even a manipulated model can only propose SQL, which still goes through both
layers above.

### Output and errors
- Jinja2 autoescaping on every page. Chart data is embedded with `tojson`, so a
  value like `</script>` stays inert.
- **Content Security Policy:** scripts, styles and images from the app only, with
  no inline scripts, event handlers or style attributes. A test scans every
  template for violations.
- Other headers: `nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy:
  same-origin`, and `Cache-Control: no-store` on pages.
- Unexpected errors are logged server-side with the full traceback. Users see a
  generic 500 page with no stack traces, SQL, paths or table names. 400, 404,
  405, 413 and 429 have friendly messages.

## Testing

```bash
python -m pytest
```

Every test uses temporary databases. The AI is replaced by a scripted fake
(`tests/fakes.py`), so no API key is needed and nothing is billed. The suite covers:

- **Integration (`test_integration.py`):**
  - the full journey (register → upload CSV and XLSX → profile → quality →
    questions with chart → history → delete → logout);
  - the route-table login, CSRF and ownership checks, plus a two-user isolation matrix;
  - malicious AI SQL that must never run;
  - prompt injection and HTML injection.
- **Security:**
  - CSRF (`test_csrf.py`);
  - sessions, revocation, expiry and throttling (`test_auth_security.py`);
  - upload limits, sniffing and zip bombs (`test_upload_validation.py`);
  - headers, CSP and error pages (`test_headers_and_errors.py`).
- **SQL layer:**
  - about 50 validator rejection cases (`test_sql_validator.py`);
  - the read-only executor, including raw SQL that skips the validator
    (`test_query_executor.py`);
  - restricted columns: 34 allowed and 75 refused queries (casts, operators,
    comparisons, nested expressions, CTEs, sub-queries), with every allowed query
    run on real SQLite (`test_sql_restrictions.py`).
- **Numerical data integrity:**
  - 40 acceptance scenarios that must either convert exactly or be flagged, never
    misread, plus the original `1,200 + 3,450 + 10,000 = 14,650` regression end to end
    (`test_acceptance_numerical_integrity.py`);
  - number and date interpretation, including round-trip property tests
    (`test_number_interpretation.py`, `test_date_interpretation.py`);
  - storage, percentages, pages and datasets uploaded before these checks
    (`test_dataset_interpretation_storage.py`, `test_percentages_and_transparency.py`,
    `test_legacy_datasets.py`).
- **Correctness:** answers and charts on a realistic 240-row dataset, checked
  against values computed independently with pandas (`test_analysis_correctness.py`).
- **Units:** parsing, profiling, quality checks, the chart builder, the AI provider,
  the pipeline, history and the demo datasets.
- **Evaluation harness (`tests/evals/`):** benchmark validation, gold answers and
  their pandas cross-check, comparison rules, the budget guard, the recorder against
  a mock HTTP transport, the 100%-agreement re-check reliability test, scoring,
  replay, reports and the hold-out lock. These tests block all network access.

## Real-model evaluation

`evals/` holds a harness that measures real Claude models answering benchmark
questions **through DataPilot's own validator, restrictions and read-only
executor**. Answers are checked against gold answers computed independently from
the source data. Methodology, scoring, budget guard and limitations:
[`docs/evaluation.md`](docs/evaluation.md).

It has been tested offline only. **No results from Claude models exist yet**, so this
README makes no performance claims. The first paid run is a $5 pilot
([`evals/PILOT.md`](evals/PILOT.md)) that needs explicit approval.

```bash
python -m evals.run --offline --limit 10      # harness self-test, no key, no cost
python -m evals.report evals/results/<run id> # report with denominators and intervals
```

A local-model mode (`python -m evals.local`) runs the same questions through the
same safeguards with a small open-weight model served by Ollama on the loopback
address, with the network disconnected. Before anything is sent to the model,
ten preflight checks must pass. They cover the engine version, the model files,
the listener, the network adapters, a clean tree and dev items only. P-10 checks
the pinned engine capabilities against the committed probe record
(`evals/capability/`). During a run, the first problem stops it, and every item
is still accounted for. The probe, two acceptance runs and one full dev run were
completed offline on 20 Dec 2026. Their results are in a **draft, unreviewed**
report ([`docs/local-evaluation-report.md`](docs/local-evaluation-report.md)),
so this README quotes no figures from it. Procedure:
[Local-model evaluation](docs/evaluation.md#local-model-evaluation-ollama).

## Known limitations

- **AI answers depend on the model.** DataPilot guarantees that only safe, read-only
  SQL runs and that every number shown comes from the database. It can't guarantee
  the query matches what you meant, so the SQL is shown under every answer. The
  explanation's wording isn't checked automatically.
- **Not yet run against the real Anthropic API.** Every automated and smoke test
  used the scripted provider. The evaluation harness for real models
  (`docs/evaluation.md`) is built and tested offline; its pilot hasn't run.
- **Invoice-style ids** such as `INV-1` are read as the number −1 with unit "INV"
  (found while building the benchmark; a fix is proposed, not yet made).
- Questions are independent: follow-ups don't carry context. They're answered
  synchronously, so the page waits for the AI (with a loading state).
- **Rate limits are in memory.** They apply per server process and reset on
  restart. Running several workers would need a shared store.
- The app has no migration tool. New optional columns are added to existing
  databases at startup, and anything else would need a manual migration.
- Charts: at most 3 series, 50 bars or 500 line points; no scatter, stacked or
  dual-axis charts. Charts need JavaScript; the table always has every value.
- **Parsing:**
  - Columns whose number format or date order can't be proved (`1,200`, `01/02/2024`)
    stay text until re-uploaded with the format declared.
  - Indian digit grouping (`1,23,456`), units such as `kg`, two-digit years and time
    zones aren't interpreted (kept as text, flagged).
  - Excel cells formatted as percentages arrive as fractions (0.1) without a `%` unit.
  - REAL arithmetic is IEEE double; integers are exact.
  - Datasets uploaded before these checks keep their tables; text that looks numeric
    is blocked from calculations until the file is re-uploaded.
  - Only the first Excel sheet is imported, and `.xls` isn't supported.
- Profiling loads the whole dataset into memory, which is fine within the upload limit.
- On Python 3.10, SQLite's per-value size limit can't be lowered, so a query that
  builds huge strings is only stopped by the time limit.
- There's no password reset or account deletion.
