# Optimization log

## Baseline

- The project imported the UCI Online Retail dataset into a local SQLite
  database (541,909 transaction rows).
- Read-only SQL validation, result limits, timeout behavior, and query audit
  were covered by 6 unit tests.
- Six dev and four test reference queries were present and executable against
  the imported data.
- No generative model had run; there was no measured Agent execution-accuracy
  result.

## 2026-12-23: observable, safer evaluation

- Added a prompt boundary treating retrieved descriptions and tool output as
  data, not instructions.
- Added elapsed time to failed SQL attempts as well as successful query
  records.
- Extended the evaluation report with per-question latency and SQL query
  counts, plus mean/median latency and mean SQL-query count.
- Added requested and resolved model revisions to run/evaluation metadata.
- Added prompt guidance to treat dataset descriptions/tool output as data, and
  added a CUDA 12.8 dependency profile for isolated Linux GPU runs.
- Tuned the default read-query deadline to 8 seconds after a cold-cache
  reference aggregation took about 4.2 seconds; explicit timeout tests still
  verify that runaway recursive queries are interrupted.
- Added deterministic evaluator and cross-table isolation tests; evaluator
  coverage uses a scripted test double, not a language model.
- Validation: `python -m unittest discover -s tests -v` — 8 tests passed;
  `compileall` passed; all 10 reference SQL queries ran on the imported UCI
  database.

## OpenAI-compatible provider and remote setup

- Added a provider factory so the same tool-calling agent and evaluation
  workflow can use either local Transformers inference or an
  OpenAI-compatible API.
- API credentials are read only from `OPENAI_API_KEY`; the key is not a CLI
  argument and is excluded from reports. Added an API-only dependency profile
  that avoids installing PyTorch, plus configuration tests that do not make
  network calls.
- The attempted CUDA environment setup on the remote host was stopped while
  large dependencies were still downloading. No model inference was started
  and no shared server services or system Python were changed.
- Validation after this change: 10 unit tests passed, `compileall` passed, and
  both CLI help commands expose the provider options.
- No hosted API request has been made; there is still no measured model
  execution-accuracy result.

## Still to do

- Select either a local model on the isolated remote GPU or a compatible API
  provider and model ID.
- Measure execution accuracy on dev, make any prompt/tool changes using dev,
  then run test once for the selected configuration.
- Record model revision, GPU, latency, and the generated JSON report. Do not
  quote a result until this run exists.

## Learning notes

- Understand the distinction between an agent tool call and generated Python
  execution; this project uses the former.
- Trace the SQLite defenses independently: read-only URI, authorizer, row cap,
  and progress-handler timeout.
- Explain the limit of execution accuracy: matching rows checks SQL results
  for this question set, not whether the final prose is fully correct.
- Keep the public UCI license and the dev/test split visible when presenting
  the project.

## 2026-12-25: real model runs, 41-question benchmark, failure-driven iterations

Model: `Qwen2.5-7B-Instruct` loaded locally on one GPU (RTX 5090), served
through `TransformersModel`; benchmark expanded from 10 to 41 questions
(28 dev / 13 test) with per-question categories and deterministic wording.

- **Baseline (original prompt, 2 tools, default sampling)**: dev 20/28
  (71.4%), strict 17/28 (60.7%), 8 failed SQL queries in 6 cases, mean latency
  3.36 s. Failure families: aggregation-scope errors (dev-12/21), multi-level
  subqueries (dev-17/25/27/28), weekday formatting (dev-15), percentage
  population (dev-16).
- **v2 — schema semantics + profiling + basic subquery rules**: added column
  descriptions, planning hints, a `profile_retail_data` tool, "per line item
  vs per invoice" rules, subquery examples, and SQLite date notes. Dev 23/28
  (82.1%), strict 22/28 (78.6%), 0 SQL errors, mean latency 3.18 s.
- **v3 — per-invoice + weekday examples**: added explicit subquery patterns
  (average invoice value, count invoices above threshold, average distinct
  products per invoice, weekday CASE mapping). Dev 24/28 (85.7%), strict 23/28
  (82.1%), 0 SQL errors, mean latency 3.62 s.
- **v4 — count-entity + threshold verification rules**: generalised "how many
  <things> have <property>" to `SELECT COUNT(*) FROM (... HAVING ...)`, added
  a condition-coverage workflow step, slimmed the profile to planning hints
  only. Dev 24/28 (85.7%), strict 22/28 (78.6%), 0 SQL errors, mean latency
  3.22 s. Prompt length increased and two previously passing cases regressed,
  which motivated trimming the prompt.
- **v5 — shorter prompt + `require_sql_evidence` guardrail + greedy decoding**:
  compact rule set with examples (average invoice value, count invoices above
  1000, average products per invoice, weekday CASE, percentage population),
  and a final-answer check that rejects answers not backed by a successful
  SQL query. Dev 26/28 (92.9%), strict 24/28 (85.7%), 0 SQL errors, mean
  latency 2.74 s.
- **v7 (final) — stronger weekday wording, example set kept at four**:
  dev 27/28 (96.4%), strict 25/28 (89.3%), 0 failed queries in 26/28 cases,
  mean latency 2.96 s; the only failure is dev-25 (two-level per-invoice
  average by country, two retries).
- **Held-out test (13 questions, run once after freeze)**: 12/13 (92.3%),
  strict 12/13 (92.3%), 0 SQL errors, mean latency 3.05 s, p95 4.86 s; the only
  failure is test-02 (average invoice value, same family as dev-25).
- Combined 41-question accuracy: 39/41 (95.1%).

Evaluation and tooling changes:

- `evaluation.py`: relaxed execution accuracy (row-order and column-order
  insensitive, two-decimal numeric comparison), strict accuracy, p95 latency,
  failed-query counts, category breakdown, and failure types.
- `database.py`: `profile_retail_data` (planning hints only; no answer-like
  counts).
- `tools.py`: three tools (`inspect_retail_schema`, `profile_retail_data`,
  `query_retail_data`); schema output now includes column descriptions.
- `agent.py`: compact prompt, four SQL-pattern examples, and the
  `require_sql_evidence` final-answer check.
- `model_factory.py`: greedy decoding (`do_sample=False`) for reproducible
  runs.
- Tests: 14 unit tests passed (`python -m unittest discover -s tests`).

Notes and limits:

- Default sampling (temperature 0.7, top-p 0.8) made runs non-deterministic;
  the same prompt varied between 23/28 and 24/28 across runs. Greedy decoding
  removed that variance and raised dev accuracy.
- The remaining weakness is two-level per-invoice aggregation (dev-25,
  test-02); `test-13` shows the pattern is not completely unsolved.
- Earlier OpenAI-compatible API path was not exercised with a live key; all
  numbers above are local `TransformersModel` runs.

## 2026-12-26: RAG layer, FastAPI/Docker/MCP, token accounting, rerun

- Knowledge retrieval (optional RAG): `retail_agent/knowledge.py` (12 curated
  business-definition notes, pure-Python BM25), `eval_retrieval.py` (15 queries,
  reports/retrieval-eval.json): **hit@1 93.3% (14/15), hit@3 100% (15/15),
  MRR 0.967**. `search_retail_definitions` is available via `--with-knowledge`.
- Agent ablation: with the retrieval tool on, dev scored **24/28 (85.7%)** vs
  28/28 (100%) without it; failures dev-17/25/26/28. The small model gets
  distracted by the extra tool/context, so the retrieval layer stays optional
  and the default config is unchanged (honest negative result kept in
  reports/dev-v8-knowledge-qwen25-7b.json).
- Token accounting: evaluation now reads smolagents `token_usage` per step and
  stores `input_tokens`/`output_tokens` per case plus totals. Final dev rerun:
  mean 9,096 input / 160 output tokens per question (254,691 / 4,471 total);
  test: 9,232 / 163 (120,010 / 2,118).
- Service layer: `app.py` FastAPI (`GET /health`, `POST /ask`, `GET /stats`;
  3 TestClient tests), `Dockerfile` + `.dockerignore` + `requirements-serve.txt`
  (Docker not installed locally, image not built), `mcp_server.py` MCP server
  over the same four tools (3 tests). Total unit tests 14 -> **20**.
- Rerun of the frozen v7 config (greedy, same prompt): dev **28/28 (100%)**,
  strict 26/28 (92.9%), mean 3.23 s, P95 7.09 s; test **12/13 (92.3%)**, strict
  11/13 (84.6%, test-06 returned unrounded 1.9604...), 0 SQL errors, mean
  3.28 s. Earlier run of the identical config was dev 27/28 (96.4%; dev-25
  failed) and test 12/13 (strict 12/13). dev-25 is borderline; report dev as
  96.4%-100% and keep both readings.

## 2026-12-28: Docker image built and smoke-tested

- `docker build -t retail-agent:local .` succeeded on the Linux GPU host
  (Docker 29.7.2, python:3.11-slim, 370 MB image).
- Container checks: `GET /health` -> 200; `POST /ask` with blank question ->
  422; `POST /ask` without `RETAIL_MODEL_ID` -> expected 503
  `RuntimeError: RETAIL_MODEL_ID is not set`; Uvicorn logs normal.
- Full `/ask` in the container needs `OPENAI_API_KEY` + `RETAIL_MODEL_ID`
  (OpenAI-compatible endpoint); not exercised. Container removed afterwards.
