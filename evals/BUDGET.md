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
