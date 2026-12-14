# Evaluation spending approvals

This file is the approval log the budget guard reads (`evals/budget.py`). A paid run must
name an approval below whose status is **APPROVED**, and its `--cap` may not exceed the
approved cap. Spending is summed across every run under the same approval
(ledger: `evals/results/budget-ledger.jsonl`, local and git-ignored).

**Only Judy changes a status to APPROVED**, for a specific run and cap. The guard refuses
anything else. Proposed or future spending stays AWAITING.

| Approval | Cap (USD) | Status | Scope | Approved by / date |
|---|---|---|---|---|
| PILOT-1 | 5.00 | AWAITING | Pilot (design §3.9): 1-item smoke test per model, then 30 dev items × 1 repetition × Haiku 5.5, Sonnet 5.5, Opus 5.5; production settings with `ai_server_fallback=False`; dev split only | (pending) |

Notes:
- The $5 pilot is the only authorised spend (decision D3). The proposed $100 overall
  maximum is **not** an approval and has no row here.
- The guard is not a billing guarantee: its costs are estimates from `evals/pricing.json`
  and the token usage the API reports. Anthropic's invoice is the authority. Set a
  spend limit in the Anthropic Console as a second safeguard.
- Prices in `evals/pricing.json` must have been re-checked within 7 days of a paid run.

Execution scope is enforced by `evals/scope.py`. Each model may claim the canonical
first dev item once (smoke), then the canonical first 30 dev items once (pilot).
Claims are persisted beside the budget ledger under its shared lock before API
execution. A claim consumes the entire scheduled allowance even if interrupted;
no automatic retries or refunds. Smoke claims do not certify smoke success: the
operator must inspect smoke results before proceeding. Keep both ledgers intact.

SDK retries remain configured as in production. Successful responses report only
observable usage; the budget retains the worst-case allowance for all configured
SDK retries in addition to the response estimate, even if no retry occurred.
This may exhaust the pilot cap early. Re-estimate feasibility before approval;
do not increase the cap or change retry settings without explicit approval.
