# Benchmark design

`cases.json` holds 41 reference questions about the UCI Online Retail table:
28 in `dev` and 13 in `test`. Each case has an `id`, `split`, `category`,
`question`, and `reference_sql`. Every reference query is executed against
`data/retail.sqlite3` during evaluation; the expected rows are recorded in the
report.

## Category counts

| category | dev | test |
|---|---|---|
| aggregation | 5 | 2 |
| customer | 3 | 3 |
| edge_case | 3 | 2 |
| filtering | 5 | 0 |
| product | 3 | 0 |
| ranking | 2 | 2 |
| ratio | 2 | 2 |
| time | 5 | 2 |

## Question design rules

1. **Deterministic output.** A question that asks for a list states the ordering
   key and tie-break (for example "highest to lowest revenue, break ties by
   country"). Money and percentages are rounded to two decimals in the question.
2. **Requested columns are explicit.** The question says which columns to
   return; evaluation does not reward extra columns.
3. **Business filter is stated when it matters.** Questions about sales,
   revenue or units sold say "exclude cancelled invoices and non-positive
   quantities". Questions about cancellations, returns, or raw row counts say
   "consider all rows" (or ask specifically about `C` invoices / negative
   quantities).
4. **Two-level questions are intentional.** `dev-25`, `dev-27`, `dev-28`,
   `test-02`, `test-12`, `test-13` require a subquery (per-invoice or
   per-customer aggregation followed by an outer aggregate). They test SQL
   planning rather than keyword matching.
5. **Held-out test split.** `test` questions are not shown to the model and are
   not used while changing prompts or tools. The dev split is used for all
   configuration choices.

## Metric

Primary metric: **execution accuracy**. The agent's last successful
`query_retail_data` result is compared with the reference query's result as a
multiset of rows:

- row order is ignored;
- column order is ignored (values are compared as a sorted tuple with a type
  tag);
- numeric values are compared after rounding to two decimals (matching the
  precision requested by the questions); strings and integers are exact.

A case passes only if a SQL query was actually executed and its rows match the
reference rows. Answering from the schema/profile text alone counts as a
failure; the agent also has a `require_sql_evidence` final-answer guardrail.

`strict_execution_accuracy` is also reported: exact row order, exact column
order, floats rounded to six decimals. It is included to show how much the
relaxed metric depends on formatting conventions.

The report also records mean/median/p95 latency, number of SQL queries and
failed SQL queries, per-category accuracy, and the full trace (executed SQL,
errors, returned rows, final answer) for every case.

## Limitations

- 41 questions is small; a single question is 2.4 points on dev and 7.7 points
  on test.
- Execution accuracy checks query results, not whether the final natural-language
  answer is fully correct. Final answers are recorded in the report for manual
  review but are not auto-graded.
- The questions were written by the project author against the same database,
  so they reflect the author's reading of the schema. The test split is held
  out, but it is not an independently collected dataset.


## Hard challenge set (`hard_cases.json`)

12 harder questions (split `hard`, category `hard`) added after the 41-question
set saturated: month-over-month LAG growth, country revenue per customer,
consecutive-month customers, per-month best non-UK country (ROW_NUMBER),
top-10 customer share, return-rate join, median 2011 invoice value, first-order
cohort months, average distinct products per invoice (multi-level), cumulative
revenue (window SUM), weekday average invoice revenue, 12-month customers.
These are **not** used for tuning; they are a challenge probe. Run with
`--split hard --cases benchmarks/hard_cases.json`.
