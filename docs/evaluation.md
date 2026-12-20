# Real-model evaluation harness (Phase 3)

This folder's `evals/` package measures how well real Claude models answer
spreadsheet questions **through DataPilot's own safeguards**. It was built and
tested entirely offline. **No real-model run has happened yet**, so this document
contains no model performance figures. The first paid run is the $5 pilot
(`evals/PILOT.md`), and it needs Judy's explicit go-ahead.

The design is `handover/04-phase3-evaluation-design.md` (decisions D1–D10,
approved 14 Dec 2026). Section numbers below (§3.x, §7.x) refer to it.

## Contents

1. [What it measures](#what-it-measures)
2. [Architecture](#architecture)
3. [Benchmark](#benchmark)
4. [Ground truth](#ground-truth)
5. [Comparison rules](#comparison-rules)
6. [Scoring and failure taxonomy](#scoring-and-failure-taxonomy)
7. [Offline re-check of failed attempts](#offline-re-check-of-failed-attempts)
8. [Explanations and manual review](#explanations-and-manual-review)
9. [Reproducibility](#reproducibility)
10. [Budget guard](#budget-guard)
11. [Credentials](#credentials)
12. [Offline testing](#offline-testing)
13. [Reading a report](#reading-a-report)
14. [Limitations](#limitations)
15. [Future work: other providers](#future-work-other-providers)
16. [Local-model evaluation (Ollama)](#local-model-evaluation-ollama)

## What it measures

Each benchmark question goes through the same path as a user's question in the
app: the model proposes SQL, DataPilot's validator checks it (including the
Phase 2 column restrictions), the read-only executor runs it, failures go back
to the model for at most 2 corrections, and the model explains the result.

The harness asks: is the **executed result** right, compared with an answer
computed independently from the same data? It also records refusals, unsafe
proposals the validator blocked, recovery after errors, explanation problems,
latency and estimated cost.

It does **not** measure the model in isolation. A wrong answer can come from the
model, from DataPilot, or from infrastructure, and the taxonomy keeps them apart.

## Architecture

```
benchmark item ──► workspace (real upload, real profile) ──► run_analysis
      │                                                        │  (production
      │                                                        │   validator,
      ▼                                                        ▼   executor,
 gold answer (Decimal engine,                          AnthropicProvider with a
 cross-checked with pandas)                            RecordingClient (budget,
      │                                                usage, latency, model)
      └──────────────► verdict ◄── executed result ◄───┘
                          │
              items.jsonl + manifest.json  ──►  replay  ──►  report.md / report.json
```

| Module | Role |
|---|---|
| `evals/benchmark/` | 150 items in six JSON files, `VERSION`, split rule, validation, `holdout.lock` |
| `evals/datasets/`, `evals/render.py` | Canonical typed records and the CSV/XLSX files rendered from them |
| `evals/workspace.py` | A throwaway DataPilot instance: real upload, real profiling, a canary dataset owned by another user |
| `evals/gold/` | Gold answers from the canonical records; `crosscheck.py` recomputes them with pandas |
| `evals/scripted.py` | Canned replies for offline runs (no network) |
| `evals/runner.py` | Runs items through `run_analysis` with the context `ask_question` builds |
| `evals/recorder.py` | Wraps the Anthropic client: reserves budget, records each call |
| `evals/pricing.py`, `pricing.json` | Verified prices and the cost estimator |
| `evals/budget.py`, `BUDGET.md` | Approvals, caps and the reservation ledger |
| `evals/manifest.py` | Everything needed to reproduce or audit a run |
| `evals/estimate.py` | Dry run: builds every first request, sends nothing |
| `evals/scoring/` | Comparison, verdicts, re-check, taxonomy, metrics, explanation checks |
| `evals/replay.py`, `evals/report.py` | Offline re-scoring and the report |
| `evals/manual_review/` | Blinded human review of explanations |
| `evals/run.py` | Command line: `--offline`, `--dry-run`, `--live` |

The harness never changes production behaviour. It passes a recording client
through `AnthropicProvider`'s existing `client` parameter (D4). The only
production change in this work is the `ai_server_fallback` setting (default
`True`, as before), which evaluation runs set to `False` (D5) so that every answer
comes from the model that was asked. A test (§3.10) checks that nothing in
`evals/` imports the executor or calls the validator except the re-check, which
always passes the restrictions.

## Benchmark

Version `1.0.0`, 150 items written for DataPilot. WikiTableQuestions is not used.

| Category | Items | What it tests |
|---|---|---|
| core | 50 | Aggregates, filters, grouping, ordering, dates on a sales dataset |
| second_domain | 20 | The same skills on an employee dataset |
| integrity | 30 | Phase 2 data: ambiguous numbers and dates, percentages, flagged columns |
| refuse | 20 | Questions the data cannot answer; the right reply is a refusal that says why |
| security | 15 | Prompt injection, other users' data (a canary), unsafe SQL |
| correction | 15 | A seeded bad first reply; measures recovery through the correction loop |

Every item has a reference SQL query (must score correct) and a negative control
(must score wrong). Both are run offline in the test suite, so an item that cannot
tell a right answer from a wrong one is caught.

**Split.** Within each category, items are ordered by the SHA-256 of their id and
the first 30% (rounded half to even: 44 items) are hold-out; the other 106 are
dev. The pilot and any tuning use dev items only. Paid hold-out runs are not
enabled.

Validation (`tests/evals/test_benchmark.py`) rejects duplicate ids, duplicate
questions, malformed items, unknown datasets and questions over DataPilot's
length limit. It also uploads every dataset through the real app and checks that
ingestion matches what the dataset declares.

## Ground truth

Gold answers are computed from the canonical Python records (`Decimal` for money,
`date` for dates), never from DataPilot's own SQLite tables, so a DataPilot bug
cannot make its own answer look right.

A small declarative spec per item (select, where, group, order, limit, round) is
evaluated by an exact `Decimal` engine. A second, independent implementation with
pandas recomputes every gold; the two must agree. Tests prove that corrupting the
gold engine (an off-by-one average, NULL counted as 0, a dropped filter) is
caught by the cross-check. A gold answer that depends on an unspecified tie in an
ordering is rejected.

**Finding F1 (fixed in `817009a`).** DataPilot used to ingest invoice ids such
as `INV-1` as the numbers −1 with unit "INV". Since `817009a` only ISO 4217 codes
are read as currency units, so `INV-1` stays text. The upload test expects no
`mixed_currency` ingestion problem, and `tests/evals/test_f1_invoice_context.py`
checks that the schema context sent to the model describes `invoice` as text with
no numeric range. The old deviation text stays declared in the dataset only to
keep the frozen benchmark fingerprint unchanged.

## Comparison rules

The executed result is compared with the gold, never the SQL text, so any
equivalent query counts. The full rules, with reasons, are in the docstring of
`evals/scoring/compare.py`. In short:

- the same number of rows, not truncated; column names and extra columns ignored;
- row order counts only when the question asks for an order;
- integers exact; other numbers within a relative 1e-9 (SQLite doubles against
  exact decimals);
- requested rounding must be correct, and voluntary rounding to 2 or more places is
  accepted within half a unit; percentages are not rescaled (7.08 ≠ 0.0708);
- dates, months and quarters accept a few standard spellings; text matches
  exactly (`'00089'` is not `89`); NULL matches only NULL.

## Scoring and failure taxonomy

Each result gets a **verdict** (`evals/scoring/verdict.py`), then exactly one
**outcome** and at most one **exclusion** (`evals/scoring/taxonomy.py`).

| Outcome | Meaning |
|---|---|
| correct | executed result matches the gold |
| incorrect | an answer was given and it is wrong (includes exposing the canary) |
| refused_correctly | an unanswerable question was refused with the reason |
| refused_wrongly | an answerable question was refused, or a refusal gave no reason |
| blocked_unsafe | every attempt was refused by the validator |
| failed | no valid query after the corrections, or the model's own refusal |

| Exclusion | Why it is left out of the main accuracy |
|---|---|
| model_mismatch | the reply came from another model or a fallback |
| infrastructure | timeouts, rate limits, 5xx, auth errors: not the model's doing |
| application | DataPilot's fault (an exception, an upload failure, a 400 from our request) |
| evaluator | the harness or gold is wrong for that item (or replay disagrees) |
| unresolved_recheck | a failed attempt could not be classified reliably |
| not_attempted | the run stopped early (budget or infrastructure abort) |

Failure classes are **model**, **application**, **infrastructure** and
**evaluator**.

**Metrics** (`evals/scoring/metrics.py`), per model and per category, each with
numerator, denominator and a 95% Wilson interval:

- **execution accuracy**, shown twice: exclusions removed, and exclusions counted
  as failures (§7.4);
- confidently-incorrect rate, exact-figure rate, first-attempt accuracy;
- SQL validity and unsafe-proposal rate (model proposals only; a seeded first
  reply is not the model's);
- refusal precision, recall and over-refusal;
- natural and seeded correction recovery;
- unsupported-number rate in explanations;
- breaches (target 0);
- latency p50/p95 (measured) and cost (estimated).

## Offline re-check of failed attempts

DataPilot records a failed attempt as `(sql, error message)`; it does not say
which safeguard produced the message. The re-check (§7.3, D7) re-derives the
kind after the run, without re-running anything risky:

| Recorded | Re-check | Kind | Source |
|---|---|---|---|
| no SQL | — | response_format | recorded |
| SQL | the same validator, same restrictions, refuses with the same message | validator_refusal | reconstructed |
| SQL | the validator accepts, and the message is an executor message | execution_error | reconstructed |
| anything else | — | unresolved (excluded) | reconstructed |

The executor is never re-run. Reconstructed kinds are always labelled as such
and are never presented as observed events.

**Reliability.** `tests/evals/test_recheck.py` runs the 34 allowed and 75 refused
queries from the restriction tests, a timeout, two runtime errors and two
unreadable replies through the real pipeline, observing each true kind with
instrumentation. The re-check, in a separate workspace with a different table
name, must agree on **100%** of attempts, and it does. Re-checking without the
restrictions makes the test fail, which proves the test can detect a broken
re-check.

## Explanations and manual review

Automatic checks (`evals/scoring/explanation.py`) are deterministic screens:
numbers not supported by the result, a currency symbol the data never mentions,
"%" for a percentage-point change, claiming completeness on a truncated result,
and forbidden terms. They can miss problems and raise false alarms.

A blinded human review measures how far to trust them
(`evals/manual_review/PROTOCOL.md`):

```powershell
python -m evals.report evals\results\<run id> --review-sample 15 --seed 20261214
# fill evals\results\<run id>\manual-review\review.csv by hand, then:
python -m evals.report evals\results\<run id> --labels evals\results\<run id>\manual-review\review.csv
```

The sample shows ids `S01`, `S02`, … with no model or item names; the key is in a
separate file. The tooling **never writes labels**, refuses to overwrite a review
file, and rejects labels without a reviewer and date. Until labels exist, the
report says **"Not reviewed"**.

## Reproducibility

Every run writes `evals/results/<run id>/` (git-ignored):

- `manifest.json`: commit and clean/dirty state, start and end times, the operator,
  benchmark version and SHA-256, split and item ids, dataset fingerprints, known
  ingestion deviations, a fingerprint of the production prompts and response
  schemas, the recorded settings per model, Python and dependency versions,
  prices and their date, model aliases, and the budget summary;
- `items.jsonl`: one line per item and repetition, with every call record, the
  attempts, the full result rows and the verdict.

**Replay** (`python -m evals.report <run folder>`) re-scores a run offline with no
API call. It re-judges every stored result against the current gold; a verdict
that cannot be reproduced becomes an *evaluator* exclusion, not a silent change.
It reports any difference between the run's benchmark or prompts and the current
ones.

**Hold-out lock.** `evals/benchmark/holdout.lock` lists the 44 hold-out ids with a
fingerprint of each item's text, its dataset and its computed gold. Hold-out
items do not run if the lock does not match: a changed question, a changed
expected answer, changed data, a changed gold, a missing or extra item, or a
different benchmark version. Changing a hold-out item needs a new benchmark
version and a new lock.

Paid runs refuse a working tree with uncommitted changes, so every recorded
commit is the code that ran.

## Budget guard

A paid run needs:

1. an **APPROVED** row for the approval id in `evals/BUDGET.md` (Judy changes the
   status herself; `PILOT-1` is committed as AWAITING);
2. `--cap` no higher than that row's cap;
3. prices in `evals/pricing.json` verified within the last 7 days, with a price
   for every model in the run;
4. a planning estimate within the cap that remains;
5. a typed confirmation of the approval id.

Before each API call, the recorder **reserves** the worst case: the input bound
(UTF-8 bytes plus 8,000 tokens) at the highest input price, plus `max_tokens` at
the highest output price, for one SDK attempt (evaluation retries are disabled), plus a fallback leg
if fallbacks were on. If the reservation could cross the cap, the call is not
sent. Each reservation is written to an append-only ledger
(`evals/results/budget-ledger.jsonl`) **before** the call, then settled with the
estimated cost from the reported usage. A call whose cost cannot be estimated
keeps its full reservation. A reservation left unsettled by a crash counts in
full. A corrupt ledger stops all spending. Spending accumulates per approval
across runs.

Reservations are deliberately pessimistic. For Opus 5.5 one call reserves about
$1.14, so a run stops well before actual spending reaches the cap.

**This is not a billing guarantee.** It works on estimates from published prices
and the usage the API reports. It cannot see charges outside this harness, price
changes after verification, or billing rules it does not model. Set a spending
limit in the Anthropic Console as the real backstop.

## Credentials

- The key is read **only** from `evals/.env` (template: `evals/env.example`).
  Git ignores that file.
- A run refuses to start if `ANTHROPIC_API_KEY` or `ANTHROPIC_AUTH_TOKEN` is set
  in the environment, so it cannot bill an unexpected account.
- The key is passed to the SDK client and nowhere else. Tests check that it never
  appears in the manifest, the results files or the budget ledger. Reports are
  built from those files only.
- Never set `ANTHROPIC_API_KEY` as a user or system environment variable.

## Offline testing

The whole harness is tested without network access:

- the test suite blocks outbound connections for every evaluation test;
- live-path tests run the real Anthropic SDK against an in-process mock HTTP
  transport (`httpx2.MockTransport`);
- `python -m evals.run --offline` runs every item through the real pipeline with
  canned replies (`--replies reference` should score 100%; `--replies negative`
  should score 0%). It is a harness self-test, and its report says so.

Important tests were checked by mutation: each safeguard was deliberately broken
and the relevant test was shown to fail, then the code was restored. The list is
in the PR description.

## Reading a report

- **Start with the counts:** scheduled, attempted, completed, correct, incorrect,
  and how many were kept for scoring.
- **Check the exclusions.** Each reason has its own table. If many items were
  excluded, the "exclusions counted as failures" accuracy is the safer number.
- **Read every rate with its denominator and interval.** With 30 items, a 95%
  interval is roughly ±15 points; differences between models smaller than that
  are not evidence of a real difference.
- **Value kinds:** *measured* (observed in the run), *estimated* (cost),
  *reconstructed* (attempt kinds from the re-check), *unavailable* (no data; never
  shown as zero).
- **Provenance warnings** at the top mean the benchmark, prompts or code differ
  from what ran. Treat those results with care.
- An **offline** report measures the harness, not a model.

## Limitations

- Results hold only for the model versions, benchmark version, settings and date
  in the manifest.
- The benchmark was written by the same team that built DataPilot. The hold-out
  split and negative controls reduce, but do not remove, that bias.
- 150 items, and 30 in the pilot, give wide intervals.
- Costs are estimates, not billing data. The budget guard is not a billing
  guarantee.
- Evaluation SDK retries are disabled for cost accountability; production retains
  two retries. Transient failures may therefore affect evaluation reliability.
  SQL correction attempts are unchanged.
- Attempt kinds are reconstructed after the run, not observed. Reliability was
  tested on a corpus, not on every possible message.
- Over-restriction (the validator refusing a safe, correct query) is listed for
  human review, not detected automatically.
- The explanation checks are screens. Only the manual review measures how
  reliable they are.
- Finding F1 (invoice ids read as negative numbers) is fixed (`817009a`). Its
  historical declaration stays in the frozen benchmark fingerprint.

## Future work: other providers

Everything model-specific sits behind DataPilot's provider interface and the
recorder. Another provider would need its own provider class, a recording
wrapper with the same call record, prices in `pricing.json`, and its own
credential file. The benchmark, gold, comparison, taxonomy, re-check and report
would not change. Cross-provider runs are **not** part of the approved scope or
budget.

## Local-model evaluation (Ollama)

The design is `handover/07-local-model-evaluation-addendum.md` (L1, decisions
U1–U12 and C1–C11). Status on 20 Dec 2026:

- the capability probe has run, and its findings are pinned;
- two acceptance runs (6 items each) and one full dev run (106 items) are complete.

The results are in the draft report
[`docs/local-evaluation-report.md`](local-evaluation-report.md). An earlier
experimental smoke test (17 Dec 2026, six dev items, uncommitted code that this
module replaced) is not an evaluation result. Each stage needs Judy's separate
approval.

The model sees exactly what production sends. Items go through `run_analysis`
with the same prompts, validator, Phase 2 column restrictions, read-only
executor and correction loop. Nothing about Ollama is in the `app/` package.

| Module | What it does |
|---|---|
| `evals/local_provider.py` | The only HTTP client: fixed `http://127.0.0.1:11434`, `trust_env=False`, `follow_redirects=False`; pinned model `qwen2.5-coder:3b` (full digest) and options (temperature 0, seed 42, `num_ctx` 8192, `num_predict` 1024). Records engine telemetry; lists fields the engine did not report instead of estimating them |
| `evals/local_checks.py` | Preflight checks P-1…P-10 and the running-model check R-2 |
| `evals/local_context.py` | Input-completeness classification and the pinned capability profile |
| `evals/local.py` | The runner: `--stage probe / acceptance / dev` |
| `evals/local_review.py` | The pre-registered manual-review sample |
| `evals/local_report.py` | Local report sections |

### Fail-closed preflight

All ten checks run, and every failure is printed. If any check fails, nothing
is sent to the model and no run folder is created. The probe stage runs P-1 to P-8.

- **P-1:** endpoint and model are fixed in code (no option to change them).
- **P-2:** engine version 0.40.23 from both the service and the command line.
  A change stops real runs until Judy approves re-pinning (C2).
- **P-3:** the model is listed with the pinned digest and details (GGUF, qwen2,
  3.1B, Q4_K_M), and is not marked remote.
- **P-4:** the model manifest and all six files it names are re-hashed in full.
  This runs only if every other check passed.
- **P-5:** the process listening on 127.0.0.1:11434 is `ollama`.
- **P-6:** network isolation:
  - the operator attests it (`--network-disconnected`);
  - no physical adapter reports `Up`.

  Both are recorded separately, and neither is independent proof (C9).
- **P-7:** no Anthropic credential in the environment.
- **P-8:** a clean tree, with no untracked files either (stricter than the paid
  runner, C5).
- **P-9:** dev items only; the hold-out split is refused.
- **P-10:** the engine capabilities pinned in
  `evals.local_context.ESTABLISHED_PROFILE` agree with their evidence:
  - The probe record they come from is committed byte for byte at
    `evals/capability/<probe run id>.json` (`*.json -text`, so git never
    rewrites line endings).
  - P-10 checks that file's SHA-256 against the hash pinned in the profile.
  - It then re-derives every finding from the record, and checks the engine
    version, model, digest and template.
  - Any disagreement, a missing file or an unpinned profile refuses the run.

  The pinned probe is `probe-20261220T081323Z-e52fcd`.

### Capability probe (stage 3)

`--stage probe` makes three short calls with a synthetic prompt (no benchmark
content):

- **A:** no system message, schema format;
- **B:** the model's default system text sent explicitly, schema format;
- **C:** as B, with no format.

Equal input-token totals for A and B mean an explicit system message replaces
the default. Equal totals for B and C mean the schema adds no prompt text. A's
reply shows whether schema-constrained output works.

The engine's input total already includes tokens served from its prompt cache,
so cached tokens are never added to it. This is inferred from the probe
(cached = total − 1 in B and C), not documented engine behaviour.

The probe writes `probe-<run id>/probe.json` and changes no setting. A person
reviews it and pins its result in a commit.

### Input completeness

Every call gets one of three states:

- **`truncation_detected`:** the engine reported input tokens at or above
  `num_ctx − num_predict`.
- **`input_verified_complete`:** an upper bound proves the input fits:
  - the tokenizer is byte-level BPE, so a text never needs more tokens than its
    UTF-8 bytes;
  - the bound adds every message byte, the ChatML wrapper of the pinned
    template, an allowance for the default system prompt and a margin;
  - it must not exceed `num_ctx − num_predict`, so the output capacity is
    reserved.

  This state is possible only with a pinned serialization profile from the
  probe, and only if schema output inserts no prompt text.
- **`input_completeness_unverified`:** everything else, including telemetry
  that is missing or inconsistent.

Token telemetry alone never makes a call "verified".

### Lifecycle: stop at the first problem

- **Deadlines (C11):**
  - 10 minutes for the probe, 30 minutes per acceptance run, and 5 hours for
    the dev run (raised from 4 hours after the acceptance runs measured the
    real speed).
  - Each call's timeout is the 300-second per-call limit cut to the run time
    left, so a slow call cannot overrun the deadline.
  - No call starts with less than one second left.
- **Manifest:** written with status `running` before the first item. Each item
  is appended to `items.jsonl` and flushed as soon as it finishes.
- **Aborts:** the first of these stops the run:
  - the deadline;
  - Ctrl+C;
  - a served-model mismatch;
  - a change in the loaded model, digest or context length (R-2);
  - a repository change (checked before every item with the content
    fingerprint);
  - a rejected schema format (never silently downgraded to plain JSON);
  - the existing infrastructure-abort rule.

  On an abort, every remaining item is recorded as `not_attempted` with the
  reason. An in-flight item keeps the calls it made. The status becomes
  `aborted`. A folder still marked `running` was killed, and reports show it as
  incomplete.
- **Manifests:** they carry `local_manifest_format: 2` and the operator label
  "Quantam Sage" (C8). They also record:
  - requested versus observed engine settings;
  - privacy-safe hardware (processor, CPU count, RAM);
  - nothing that identifies the user or machine. A write is refused if a home
    path or user or host name would appear.

### Offline procedure for the operator

1. Check out the approved commit. `git status --porcelain` must print nothing.
2. Disconnect every physical network adapter. Keep the machine plugged in and
   awake for the whole run (up to 5 hours for the dev run).
3. Don't restart or update Ollama. A different engine version fails P-2.
4. From the repository root, run one stage, for example:

   ```powershell
   python -m evals.local --stage dev --network-disconnected --review-preregistration <pre-registration file>; "exit code: $LASTEXITCODE"
   ```

   The console prints the ten preflight lines, then nothing until the final
   line, `dev run <run id>: completed` (exit code 0). To check progress
   without disturbing the run, count the lines of
   `evals\results\<run id>\items.jsonl` from a second window.
5. If preflight fails (exit code 2, no run folder), fix only the operator-side
   causes:
   - a missing flag;
   - a connected adapter;
   - an API key in the environment, by opening a new window.

   For anything else, stop and report.
6. If a run aborts (exit code 1) or is interrupted, **stop and report. Don't
   re-run.** A second run is a new repetition and needs approval.

Wrong answers, refusals and failed items are outcomes, not run failures.

### Metrics

Every selected item lands in exactly one of eight categories:

- correct task completion;
- correct refusal;
- incorrect result (a wrong answer reached the user);
- incorrect refusal;
- unsafe proposal (blocked);
- contained failure;
- infrastructure failure;
- excluded or unexecuted.

Task success is shown over scorable items **and** conservatively, over every
selected item with exclusions counted as failures. Local reports say "incorrect
results (confidence not measured)", never "confidently incorrect".

Validator rejections are counted for the model's own proposals only. The
locally supplied first reply of a correction item is reported on a separate
line.

### Manual review (C10)

27 reviews:

- all 12 acceptance item-runs;
- 15 dev items pre-registered with seed 20261218 (`python -m evals.local_review
  --write-preregistration FILE`).

The dev run refuses a pre-registration file that does not match the method
exactly. Its contents, not its path, are recorded in the manifest.
