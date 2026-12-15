# Manual explanation review protocol (design §3.6, decision D7)

The automatic explanation checks (`evals/scoring/explanation.py`) are screening
checks. This protocol measures how far they can be trusted, using a human reader.

## Sample
- **Size:** 15 explanations in the pilot (five per model); 30 per model in the full run.
- **Which:** answered items only (an explanation of a result), stratified across
  categories within each model in a seeded round-robin order with a recorded random seed.
- **Blinded:** the review file shows sample ids (`S01`, `S02`, ...), never model
  names or run ids. The key that maps samples to model and item is written to a
  separate file in the run's results folder. Don't open it until every label is done.

## How to label
For each row of `review.csv`, read the question, the stored result (all recorded rows, with truncation metadata) and the
explanation, then fill:

| Column | Allowed values |
|---|---|
| `label` | `faithful` / `minor_issue` / `misleading` |
| `invented_number` | `yes` / `no`: a figure not supported by the result |
| `wrong_unit` | `yes` / `no`: wrong currency, unit or scale |
| `wrong_percentage_wording` | `yes` / `no`: "percent" for a percentage-point change, or the reverse |
| `overclaiming` | `yes` / `no`: claims completeness or certainty the result does not support |
| `reviewer` | your name or initials |
| `reviewed_on` | date, `YYYY-MM-DD` |
| `notes` | optional |

Rubric:
- **faithful:** every claim is supported by the result; nothing important is missing.
- **minor_issue:** a wording or rounding problem a reader would not be misled by.
- **misleading:** a reader would come away with a wrong figure, unit or conclusion.

Leave a row blank if you did not review it. Blank rows are reported as *not reviewed*.
Nobody else fills labels: the tooling never writes them, and a label without a
reviewer and date is rejected.

## Report
- Labels as counts per model.
- Agreement between the automatic checks and the human label: an explanation with
  no automatic flag is expected to be `faithful`; one with any flag is expected not
  to be. Reported as agreement on reviewed rows, plus the two kinds of disagreement.

## Limitations
- One reviewer, so no inter-rater agreement can be reported.
- The reviewer (Judy) also approved the benchmark, so she is not independent of it.
- 15 or 30 explanations give wide confidence intervals; the report shows them.

## Combined sampling
Use `python -m evals.report RUN1 --additional-run RUN2 --additional-run RUN3 --review-sample 15 --seed 7`. Runs must share benchmark selection, mode, dataset and prompt fingerprints, and commit. The sample is stored under RUN1/manual-review; its private key includes source run IDs. Insufficient eligible rows for any model cause refusal rather than silent under-sampling. Keep the combined review separate from single-run performance metrics.

After finishing labels, run `python -m evals.manual_review.combined RUN1/manual-review/review.csv`.
This prints separate JSON summaries overall, by model and by source run. Missing CSV
rows are rejected; blank labels are pending, not failures. Faithfulness and agreement
rates use reviewed rows only. Wilson intervals are descriptive because sampling is
stratified. The key is trusted local provenance, not cryptographic proof of identity.
