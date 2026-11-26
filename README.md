# DataPilot

An AI-powered data analysis platform: upload CSV and Excel files, explore them,
check their quality, and ask questions about them in natural language.

**Current status: Phase 3** (AI-powered natural language to SQL).

## Features

### Phase 1: foundation and dataset management

- User registration, login and logout (bcrypt password hashes, signed session cookie).
- Upload CSV (encoding and `, ; tab |` delimiter detection) and Excel `.xlsx` (first sheet).
- Automatic column type detection: integer, float, boolean, datetime, text.
- Each upload stored in its own isolated SQLite table.
- Dataset list, dashboard, metadata/column view, paginated preview and deletion.
- Every dataset lookup is restricted to its owner on the server.

### Phase 2: data profiling and quality analysis

All profiling and quality checks are deterministic Pandas code. No AI is involved, and the
uploaded data is never modified.

- **Automatic profiling at upload**: record and column counts, missing values per column,
  duplicate records, numeric statistics (mean, standard deviation, min, quartiles, max),
  date ranges, true/false counts, and unique counts with the top values for text columns.
- **Data quality page** (`/datasets/{id}/quality`): each finding has a severity
  (high, medium, low or info), the affected columns, the supporting statistics, a short
  explanation and a recommendation. Checks:

  | Check | Rule |
  | --- | --- |
  | Missing values | Severity by share of rows: ≥ 50% high, ≥ 5% medium, otherwise low |
  | Empty column | Every value missing |
  | Duplicate records | Exact copies of an earlier row (≥ 10% of rows is high) |
  | Outliers | Outside 1.5 × IQR, for numeric columns with at least 8 values |
  | Mixed numbers and text | Text column where ≥ 50% of values are numeric |
  | Formatted numbers | Numbers with thousands separators, currency symbols or `%` |
  | Inconsistent dates | Text column of mostly dates with invalid or differently formatted entries |
  | Whitespace | Values with leading or trailing spaces |
  | Inconsistent capitalisation | Categories differing only by case (`North` / `north`) |
  | Constant column | Only one distinct value |
  | Identifier / high cardinality | Unique per row (ID-like), or ≥ 90% unique free text |

- Profiles are stored as versioned JSON in `data_profiles`. Datasets uploaded before
  profiling existed, or under an older profile version, are profiled automatically
  the first time they are viewed. If profiling fails, the upload still succeeds.

### Phase 3: AI analyst (natural language to SQL)

Each dataset has an **Ask AI** tab (`/datasets/{id}/analyze`):

1. You ask a question, e.g. *"Which product generated the most revenue?"*
2. The AI (Claude, via the Anthropic API) receives the question and a description
   of **this dataset only**: column names, types and profile summaries. It returns
   a single SQL query, or says the question can't be answered from these columns.
3. DataPilot validates the SQL and runs it itself on a read-only connection (see
   *Security model of the SQL layer* below).
4. If the query is rejected or fails, the error is sent back to the AI for a
   correction, at most `AI_MAX_CORRECTIONS` times (default 2).
5. The actual result rows are sent to the AI for a short plain-language explanation.
6. The page shows the question, the explanation, the result table and the SQL that
   ran, which you can expand. Every question is saved in your history for that dataset.

All numbers come from SQLite. The AI is told not to invent or calculate figures,
and it never sees the database. If the query fails, DataPilot reports the failure
itself rather than asking the AI to describe results that don't exist. If the
explanation call fails, the real results are still shown.

Without an API key the app works as before, and the Ask AI tab explains how to
enable the feature.

## Getting started

Requires Python 3.10+.

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env        # then set SECRET_KEY, and ANTHROPIC_API_KEY for the AI analyst
uvicorn app.main:create_app --factory --reload
```

Open http://127.0.0.1:8000, create an account, and upload a file.

To enable the AI analyst, put an Anthropic API key in `.env` (`ANTHROPIC_API_KEY=...`)
and restart. The default model is `claude-opus-5-5` with `AI_EFFORT=low`; both are
configurable. Requests use structured JSON output and Anthropic's server-side refusal
fallback.

Run the tests:

```bash
python -m pytest
```

Tests use temporary databases and never touch `data/`. The AI is replaced by a scripted
fake (`tests/fakes.py`), so no API key is needed and nothing is billed.

## Configuration

All settings come from environment variables or `.env` (see `.env.example`):

| Variable | Default | Purpose |
| --- | --- | --- |
| `SECRET_KEY` | dev value | Signs session cookies. **Set it in production.** |
| `APP_DATABASE_PATH` | `data/app.db` | Users and dataset metadata |
| `DATASETS_DATABASE_PATH` | `data/datasets.db` | Uploaded dataset tables |
| `MAX_UPLOAD_SIZE_MB` | `20` | Upload size limit |
| `PREVIEW_PAGE_SIZE` | `50` | Rows per preview page |
| `SESSION_HTTPS_ONLY` | `false` | Mark the session cookie `Secure` |
| `ANTHROPIC_API_KEY` | empty | Enables the AI analyst. Empty = feature off |
| `ANTHROPIC_MODEL` | `claude-opus-5-5` | Claude model used for SQL and explanations |
| `AI_EFFORT` | `low` | Reasoning effort: `low`, `medium`, `high`, `xhigh`, `max` |
| `AI_MAX_TOKENS` | `16000` | Output token limit per AI request |
| `AI_TIMEOUT_SECONDS` | `60` | Timeout for each AI request |
| `AI_MAX_CORRECTIONS` | `2` | Times a rejected/failed query is sent back for correction (0–5) |
| `AI_EXPLANATION_ROWS` | `50` | Result rows included in the explanation request |
| `QUERY_MAX_ROWS` | `500` | Maximum rows a query may return |
| `QUERY_TIMEOUT_SECONDS` | `5` | Queries running longer are stopped |
| `MAX_QUESTION_LENGTH` | `1000` | Maximum question length in characters |

## Architecture

```
app/
  main.py              App factory: settings, databases, middleware, routers, error handlers
  config.py            Settings (pydantic-settings)
  database.py          SQLite engines + session factory
  models.py            ORM models: User, Dataset, DatasetColumn, DataProfile, AnalysisHistory
  schemas.py           Pydantic form/result schemas
  security.py          Password hashing
  dependencies.py      DB session, current user, settings dependencies
  web.py               Template rendering, flash messages, filters
  routers/             Thin HTTP handlers (auth, dashboard, datasets, analysis)
  services/
    auth_service.py      Registration and authentication
    file_parser.py       CSV/Excel reading, column naming, type detection
    dataset_storage.py   Create/read/drop dynamic dataset tables
    dataset_service.py   Upload orchestration, ownership checks, preview, deletion
    profiling.py         Pandas column/dataset profiling
    data_quality.py      Deterministic data-quality checks
    profile_service.py   Store profiles; lazy (re)profiling of existing datasets
    ai_provider.py       AIProvider interface + Anthropic implementation
    sql_validator.py     Parser-based validation of AI-generated SQL
    query_executor.py    Read-only, single-table, time- and row-limited execution
    analysis_pipeline.py Prompts, NL -> SQL -> results -> explanation, correction loop
    analysis_service.py  Runs questions for a user's dataset and stores history
  templates/           Jinja2 templates
  static/css/          Stylesheet
tests/                 pytest suite
```

### Dataset storage

DataPilot uses **two SQLite files**:

- `app.db` holds users, dataset metadata and column metadata (SQLAlchemy ORM).
- `datasets.db` holds one table per uploaded file.

Table names are generated by the application as `ds_<32 hex chars>`. They never
come from user input, and are re-validated against that pattern before being used
in SQL. Column headers are converted to unique lowercase `snake_case` names, and
the original headers are kept in `dataset_columns`.

Keeping uploaded data in its own file means that the read-only query layer added
in Phase 3 can be given access to dataset tables without application tables such
as `users` being reachable at all.

### Security model of the SQL layer

The AI's SQL is treated as untrusted. It has to pass two independent layers, and
either one alone blocks access outside the selected dataset:

**1. Static validation (`sql_validator.py`)**, using the sqlglot SQL parser:
- exactly one statement, and it must be a `SELECT` (CTEs and `UNION` allowed);
- no `INSERT`/`UPDATE`/`DELETE`/`REPLACE`/`DROP`/`ALTER`/`CREATE`, `PRAGMA`,
  `ATTACH`/`DETACH`, `VACUUM` or transaction statements anywhere in the tree;
- the AI only knows the table as `dataset`. Every table reference must be `dataset`
  or a CTE defined in the same query, so `sqlite_master`, `users`, other datasets'
  `ds_...` tables and schema-qualified names are rejected;
- no table-valued functions (`pragma_table_info`, `json_each`, ...) and no
  file, extension or internal functions (`load_extension`, `readfile`,
  `writefile`, `sqlite_*`, `randomblob`, ...);
- the SQL that runs is regenerated from the parsed tree, with comments removed
  and `dataset` replaced by the real table name. What runs is exactly what was checked.

**2. Restricted execution (`query_executor.py`)**:
- `datasets.db` is opened with `mode=ro` and `PRAGMA query_only=ON`. The
  application database (users, password hashes, history) is a separate file that
  this connection never opens;
- a SQLite **authorizer** allows only `SELECT`, reads of the one selected table,
  CTE reads and non-blocked functions. Everything else is denied when the query is prepared;
- a progress handler stops queries after `QUERY_TIMEOUT_SECONDS`;
- results are capped with an outer `LIMIT` and `fetchmany` at `QUERY_MAX_ROWS`,
  with a "truncated" flag;
- error messages never reveal the internal table name.

Ownership is checked before anything runs. Analysis pages and history are filtered
by the logged-in user, and another user's dataset returns 404. Tests cover both
layers separately, including raw SQL that skips the validator.

Prompt content from users and datasets (questions, sample values, results) is
JSON-encoded inside tagged sections, with `<` and `>` escaped so it cannot close
the tags. The system prompts tell the AI to treat it as data.

### Type detection and storage

| Detected type | SQLite type | Notes |
| --- | --- | --- |
| integer | INTEGER | Values with leading zeros (e.g. `007`) stay text |
| float | REAL | |
| boolean | INTEGER | `true`/`false` stored as 1/0 |
| datetime | TEXT | ISO-8601 (`YYYY-MM-DD[ HH:MM:SS]`), works with SQLite date functions |
| text | TEXT | |

Empty cells and the placeholders `NA`, `N/A`, `NaN`, `null` and `None` are stored as NULL.
Rows that are completely empty are skipped. Text values are stored exactly as uploaded,
including any surrounding spaces. Nothing else in the data is modified.

## Known limitations

- **AI answers depend on the model.** DataPilot guarantees that only safe, read-only SQL
  runs and that the numbers shown come from the database. It cannot guarantee that the
  query matches what you meant. Check the SQL under each answer. The explanation is
  instructed to use only the returned rows, but its wording is not checked automatically.
- Questions are answered one at a time. Follow-up questions ("and for last year?") don't
  carry context from earlier answers.
- Questions are answered synchronously. A slow AI response keeps the request open (up
  to `AI_TIMEOUT_SECONDS` per AI call, with SDK retries).
- On Python 3.10 SQLite's per-value size limit can't be lowered, so a query that builds
  very large strings is only stopped by the time limit.

- Ambiguous dates such as `01/02/2024` are read month-first.
- Numbers with thousands separators (`1,234`) are detected as text. The quality page flags them.
- Date columns that mix formats in which every value is still a valid date (e.g. `2024-01-05`
  and `01/05/2024`) are normalised at upload, so the mix can't be reported afterwards.
- Profiling loads the whole dataset into memory. That is fine within the upload size limit,
  but it would need sampling for much larger datasets.
- Text values in datasets uploaded before Phase 2 were stored with surrounding spaces
  removed, so the whitespace check finds nothing in those datasets.
- Only the first sheet of an Excel workbook is imported. Legacy `.xls` files are not supported.
- The upload size limit is checked after the request body has been received.
  Put a reverse-proxy body limit in front of the app in production.
