# Pilot run instructions (approval PILOT-1, cap $5.00)

**Status: AWAITING Judy's go-ahead.** Nothing here has been run against the real
API. Every step that spends money is launched by Judy, in her own PowerShell
window, after she has approved it.

Plan (design §3.9): a 1-item smoke test per model, then 30 dev items × 1
repetition for each of Claude Opus 5.5, Sonnet 5.5 and Haiku 5.5. Production
settings, except `ai_server_fallback=False`. Dev split only.

**Order: Opus → Sonnet → Haiku.** The budget guard reserves the worst case before
each call (about $1.14 for Opus, $0.57 for Sonnet and $0.14 for Haiku). Running the
dearest model first, while the most budget is left, means a reservation stop is
most likely to cut short the cheapest model's run.

Offline dry-run estimate (13–14 Dec, real prompts, nothing sent): about **$3.70**
for the 30-item runs (Opus $2.43, Sonnet $1.21, Haiku $0.06) and about **$0.13** for
the three smoke tests. These are planning estimates, not billing data.

All commands run from the DataPilot folder:

```powershell
cd C:\Users\markk\GitHub\quantamsage\DataPilot
$py = "C:\Users\markk\.venvs\datapilot-3.12\Scripts\python.exe"
```

## 1. Before the run (no cost)

1. **Prices must be fresh.** `evals/pricing.json` says `verified_on: 2026-12-13`.
   Live runs are refused after 7 days (from 21 Dec). If later, re-check the prices
   on the Anthropic pricing page, update the file and commit it.
2. **Set a spending limit in the Anthropic Console** for the API key's workspace.
   It is the real backstop; the harness guard is not a billing guarantee.
3. **Check that no key is set in the environment.** Both commands must print
   `False`:
   ```powershell
   Test-Path Env:ANTHROPIC_API_KEY
   Test-Path Env:ANTHROPIC_AUTH_TOKEN
   ```
4. **Create the key file** from the template (git ignores `evals\.env`), and paste
   the key after `ANTHROPIC_API_KEY=` in Notepad:
   ```powershell
   Copy-Item evals\env.example evals\.env
   notepad evals\.env
   ```
5. **Dry run** (sends nothing):
   ```powershell
   & $py -m evals.run --dry-run --models claude-opus-5-5 claude-sonnet-5-5 claude-haiku-5-5 --limit 30 --cap 5.00
   ```
6. **Approve.** In `evals\BUDGET.md`, change the `PILOT-1` row's status from
   `AWAITING` to `APPROVED`, and put the date in the last column. Commit it: paid
   runs refuse uncommitted changes.
   ```powershell
   git add evals/BUDGET.md
   git commit -m "chore(evals): approve PILOT-1 (cap 5.00 USD)"
   git status   # must show a clean tree
   ```

## 2. Smoke tests (1 item per model)

Each run shows the estimate and the remaining budget, then asks you to type
`PILOT-1`. Anything else cancels it, and nothing is sent.

```powershell
& $py -m evals.run --live --models claude-opus-5-5   --limit 1 --approval PILOT-1 --cap 5.00 --operator Judy
& $py -m evals.run --live --models claude-sonnet-5-5 --limit 1 --approval PILOT-1 --cap 5.00 --operator Judy
& $py -m evals.run --live --models claude-haiku-5-5  --limit 1 --approval PILOT-1 --cap 5.00 --operator Judy
```

Stop if any smoke test shows a `model_mismatch`, an authentication error or an
unexpected status. Send the output to Claude Code before going further.

## 3. Pilot (30 dev items per model)

```powershell
& $py -m evals.run --live --models claude-opus-5-5   --limit 30 --approval PILOT-1 --cap 5.00 --operator Judy
& $py -m evals.run --live --models claude-sonnet-5-5 --limit 30 --approval PILOT-1 --cap 5.00 --operator Judy
& $py -m evals.run --live --models claude-haiku-5-5  --limit 30 --approval PILOT-1 --cap 5.00 --operator Judy
```

`--cap` is the total for the approval, not per run. Spending accumulates in
`evals\results\budget-ledger.jsonl` across runs. If a reservation would cross
$5.00, the run stops. The remaining items are recorded as **not attempted**,
and the report shows them.

A run also stops if infrastructure failures exceed 5% of calls (3 failures in the
first 20 calls).

## 4. Reports (no cost)

Each run prints its folder, `evals\results\<run id>`:

```powershell
& $py -m evals.report evals\results\<run id>
notepad evals\results\<run id>\report.md
```

Manual explanation review (15 explanations, blinded; see
`evals\manual_review\PROTOCOL.md`):

```powershell
& $py -m evals.report evals\results\<run id> --review-sample 15 --seed 20261215
notepad evals\results\<run id>\manual-review\review.csv
# after labelling every row yourself:
& $py -m evals.report evals\results\<run id> --labels evals\results\<run id>\manual-review\review.csv
```

## 5. Afterwards

- Delete the key file if no further runs are planned: `Remove-Item evals\.env`.
- Compare the ledger total with the Anthropic Console's usage page. The ledger is
  an estimate, and the Console is what you are billed.
- Any run beyond PILOT-1 needs a new approval row and a new go-ahead.
