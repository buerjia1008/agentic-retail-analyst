# Failure analysis

Model: `Qwen2.5-7B-Instruct` (local, single GPU). Benchmark: 41 questions
(28 dev / 13 test). Primary metric: execution accuracy (see
`benchmarks/README.md`).

## Baseline: 20/28 dev (71.4%)

The baseline used the original two tools (`inspect_retail_schema` returning
only column names/types, and `query_retail_data`), the minimal prompt, and the
model's default sampling. Eight cases failed; 8 SQL queries errored across 6
cases.

| case | failure symptom | root cause | fix applied |
|---|---|---|---|
| dev-12 | `AVG(unit_price)` grouped by `invoice_no`, `LIMIT 1` | model treated "average unit price" as per-invoice | "average per line item = AVG over rows; do NOT add GROUP BY invoice_no" |
| dev-21 | `AVG(quantity)` grouped by `invoice_no`, `LIMIT 1` | same | same |
| dev-15 | selected `strftime('%w')` (`'4'`) and answered "Friday" | did not map weekday index to a name, then mislabeled it | explicit CASE-mapping rule + example; answer now checked against SQL |
| dev-16 | `SUM(quantity*unit_price)` and `SUM(unit_price)` both filtered to UK | denominator used the subset instead of the whole filtered population | dedicated share/percentage rule with the numerator/denominator population spelled out |
| dev-17 | `JOIN ... HAVING COUNT(DISTINCT invoice_no) > 10` returned 0 | multi-step count-entities query built wrongly | "how many <things> have <property> = SELECT COUNT(*) FROM (GROUP BY ... HAVING ...)" + example |
| dev-25 | inner query grouped only by country, then wrong `AVG`; later a bad join | two-level "per invoice then per country" aggregation not planned | explicit two-level rule + SQL example; **still the residual failure family** |
| dev-27 | `SUM(...)` inside `WHERE` then line-level `> 1000` | "invoice total above X" misread as line-item threshold; SQL error `misuse of aggregate` | subquery pattern example + threshold verification step |
| dev-28 | `AVG(COUNT(DISTINCT stock_code))` (4 SQL errors) | nested aggregate written in one SELECT | subquery pattern example for average products per invoice |

Cross-cutting observations:

- **Schema semantics mattered more than wording.** The original schema tool
  only returned `name`/`type`; the model guessed that `quantity` could be
  negative and that `invoice_no` had cancellation prefixes. Adding column
  descriptions removed 8/8 SQL errors on the next run.
- **The model tends to produce a "flat" `GROUP BY` query** when a question
  needs two aggregation levels. Explicit pattern-level rules and examples were
  more effective than longer general instructions.
- **Sampling added variance.** Under the model's default sampling (temperature
  0.7, top-p 0.8), the same prompt scored between 23/28 and 24/28 across runs
  and produced transient SQL errors. Greedy decoding (`do_sample=False`)
  removed that variance and scored higher (26/28, then 27/28 on dev) while
  cutting mean latency.
- **Profile leakage.** In v2/v3 the rich dataset profile contained counts such
  as `rows_negative_quantity`, so the agent answered `dev-06` from the profile
  without running SQL, which the execution metric (correctly) marks as a
  failure. The profile was slimmed to planning hints only, and a final-answer
  guardrail (`require_sql_evidence`) rejects answers that have no successful
  query behind them.

## Final configuration: dev 27/28 (96.4%) / 28/28 (100%) across two greedy runs; test 12/13 (92.3%)

Two reruns of the identical frozen v7 configuration (greedy, same prompt):

| run | dev | dev strict | test | test strict |
|---|---|---|---|---|
| first | 27/28 (96.4%; dev-25 failed) | 25/28 (89.3%) | 12/13 (92.3%) | 12/13 (92.3%) |
| second (latest) | **28/28 (100%)** | 26/28 (92.9%) | 12/13 (92.3%) | 11/13 (84.6%; test-06 unrounded 1.9604) |

`dev-25` is borderline: the same prompt fails it in one greedy run and passes it
in the next; `test-02` fails in both runs. Token accounting was added in the
second run only (mean 9,096 input / 160 output tokens on dev; 9,232 / 163 on test).

Remaining failures:

| case | split | symptom | diagnosis |
|---|---|---|---|
| dev-25 | dev (borderline) | `AVG(quantity * unit_price) GROUP BY country` | averaged line revenue instead of per-invoice totals; failed in run 1, passed in run 2 |
| test-02 | test (stable) | `ROUND(AVG(quantity * unit_price), 2)` | same family: "average invoice value" answered as average line value |

Both residual failures are the same missing skill: **compute per-invoice
totals first, then aggregate those totals**. The agent passed a harder variant
(`test-13`: average invoice value by country with a minimum of 100 invoices)
and the per-invoice count/average cases, so the weakness is specifically the
bookkeeping of the second level when the question does not say "subquery".

Candidate next steps (not yet applied):

1. Force a two-query workflow for any question containing "average invoice
   value" or "per invoice": first query the per-invoice totals, then aggregate
   them in the second query instead of inlining a subquery.
2. Add a lightweight SQL plan self-check: after writing SQL, count the
   aggregation levels and compare them with the wording ("per invoice", "per
   country").
3. Re-test with a stronger model (e.g. Qwen3-8B or a 14B model) and report
   the same benchmark for comparison.

## Answer-level check

The final dev run's final answers were manually inspected: every passing case
stated the correct number in prose. One baseline failure (`dev-15`) showed a
prose answer that contradicted its own SQL result (`4` = Thursday, answer said
Friday), which is why the report keeps both the SQL trace and the final answer.
Execution accuracy alone would not catch that kind of prose error.


## Optional retrieval layer (2026-12-26)

The BM25 knowledge layer retrieves the right business-definition note with
hit@1 93.3%, hit@3 100% (MRR 0.967) on 15 queries. Wiring it into the agent as
a fourth tool (`--with-knowledge`) scored dev 24/28 (85.7%) — worse than 28/28
without it; failures were dev-17/25/26/28 (extra tool/context distracts the 7B
model). Kept optional and off by default; deterministic pre-retrieval or a
router is the natural next experiment.
