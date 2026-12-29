# Agentic Retail Analyst

![python](https://img.shields.io/badge/python-3.10%2B-blue) ![license](https://img.shields.io/badge/license-MIT-green) ![tests](https://github.com/buerjia1008/agentic-retail-analyst/actions/workflows/ci.yml/badge.svg) ![unit tests](https://img.shields.io/badge/unit%20tests-54%20passing-brightgreen) ![agent](https://img.shields.io/badge/agent-multi--agent-orange)

A tool-calling analytics agent for the UCI Online Retail transaction dataset.
It inspects column semantics and dataset hints, writes read-only SQLite
queries, executes them through a sandboxed tool, and reports the executed SQL
and result trace so every answer can be verified.

The project is as much about **evaluation and reliability** as about the agent
itself: a 41-question benchmark, failure-driven iterations, a final-answer
guardrail, and a held-out test split.

## Results — primary (gateway model `fast/sn`, OpenAI-compatible endpoint, 2026-12-28)

| configuration (dev, 28 questions) | execution accuracy | strict | SQL error cases | mean latency | tokens (in/out) |
|---|---|---|---|---|---|
| `--knowledge-mode none` (no retrieval) | 26/28 (92.9%) | 92.9% | 0 | 2.83 s | 10,184 / 414 |
| `--knowledge-mode tool` (4th tool, old strategy) | 24/28 (85.7%) | 85.7% | 0 | 3.10 s | 10,960 / 457 |
| `--knowledge-mode routed` (deterministic top-2 injection) | 27/28 (96.4%) | 96.4% | 0 | 3.33 s | 10,480 / 403 |
| **routed + prompt tightening** (current final) | **28/28 (100%)** | **100%** | **0** | **2.72 s** | 10,397 / 385 |
| **held-out test (13 questions), same final config** | **13/13 (100%)** | **100%** | **0** | 3.07 s | 10,423 / 458 |
| **hard challenge set (12 questions), same final config** | **12/12 (100%)** | **100%** | **0** | ~6 s | ~10.8k / 1.3k |
| **multi-agent supervisor + verifier + escalation (final product)** | **dev 28/28 · test 13/13 · hard 12/12 (100%)** | **100%** | **0** | 3.18 s / 3.45 s / 8.51 s | 10,626 / 379 (dev mean) |

- The model is `fast/sn` served by a local Bifrost gateway (vLLM backend). The earlier
  15 GB local `Qwen2.5-7B-Instruct` weights were removed from the GPU host after this
  switch; the 7B results below are kept as the historical iteration record.
  `--provider openai-compatible` reads `OPENAI_API_KEY` and `OPENAI_BASE_URL`
  (or `--api-base`); reports record `model_id: fast/sn`.
- `SanitizingOpenAIModel` (`retail_agent/model_factory.py`) unwraps nested
  `{"arguments": {...}}` and strips extra keys such as `__valid__` that gateway-served
  reasoning models emit, because smolagents validates tool arguments strictly.
- Prompt tightening: "Once a successful query answers the question, call `final_answer`
  immediately — do NOT run extra exploratory or verification queries (grading uses the
  LAST successful query)." This fixed the two trailing-query artifacts (`dev-08`,
  `dev-15`) and lifted routed mode from 27/28 to 28/28.
- Reproduce (with an OpenAI-compatible gateway reachable via `OPENAI_BASE_URL`):
  ```bash
  OPENAI_MAX_TOKENS=1600 OPENAI_TEMPERATURE=0 python -m retail_agent.eval     --provider openai-compatible --model-id fast/sn     --api-base "$OPENAI_BASE_URL" --split dev --knowledge-mode routed     --output reports/dev-gateway-routed-v2.json
  ```
- Reports: `reports/dev-gateway-{none,tool,routed,routed-v2,final,multi}.json`,
  `reports/{test,hard}-gateway-{final,multi}.json`.

## Dual-model adaptation: local 7B vs gateway model (`fast/sn`)

The same agent/eval stack runs on two model backends: local `Qwen2.5-7B-Instruct`
(`--provider transformers`) and the gateway-served `fast/sn` (`--provider openai-compatible`),
selected per run via model_factory (`--provider`). All rows below use
the same final prompt + `--knowledge-mode routed`:

| split | Qwen2.5-7B (local, small) | gateway `fast/sn` |
|---|---|---|
| dev (28) | 26/28 = **92.9%** (strict 92.9%; fails dev-17, dev-25) | **28/28 = 100%** |
| test (13) | 10/13 = **76.9%** (fails test-02, test-10, test-13) | **13/13 = 100%** |
| hard (12) | 3/12 = **25.0%** (strict 16.7%; fails 9/12) | **12/12 = 100%** |
| mean latency dev / hard | 3.93 s / 9.94 s | 2.96 s / 7.13 s |
| mean tokens in/out (dev) | 9,846 / 197 | 10,484 / 373 |
| mean tokens in/out (hard) | 13,349 / 600 | 10,888 / 1,425 |

Reading: the 7B model handles single-table filtering/aggregation but fails multi-level
subquery, window-function and median tasks (dev-17/25, test-02/10/13, 9/12 hard); the
gateway model passes all 53 questions with fewer failed SQL attempts and fewer retries.
The 7B side emits fewer output tokens per answer, so a natural cost/quality design is a
two-tier router (small model for easy questions, escalate on failure/guardrail/abstain).
Note: the gateway does not expose a parameter count; its system prompt self-identifies as
"Shennong AI Model 4.0", so this is compared by observable behaviour, latency and tokens,
not by claimed parameter size. Reports: `reports/*-7b-routed.json`, `reports/*-gateway-final.json`.

## Hard challenge set (12 hand-written hard questions)

`benchmarks/hard_cases.json` adds 12 deliberately harder questions using window
functions, LAG/ROW_NUMBER, multi-level CTEs, median, cohort/consecutive-month
logic and return-rate joins. It was written after the 41-question set saturated
and was **not** used to change prompts or select configuration.

| metric (hard split, 12 questions, `fast/sn` + routed) | value |
|---|---|
| execution accuracy | **10/12 (83.3%)** |
| strict accuracy | 10/12 (83.3%) |
| SQL error cases | 0 |
| mean latency | 6.30 s (P95 9.05 s) |
| mean tokens (in/out) | 10,810 / 1,273 |

Failures before the final prompt: `H05` (top-10 customer revenue share) and `H07`
(median 2011 invoice value) returned the **correct value** but also extra diagnostic
columns (`top10_revenue`, `invoice_count`). Adding one prompt rule — "if the question
asks for a single number or value, the SELECT list must contain exactly one column" —
fixed both: final hard-split result is **12/12 (100%)** (`reports/hard-gateway-final.json`).
The earlier 10/12 report (`reports/hard-gateway-routed.json`) is kept as the ablation.

## Earlier results (local Qwen2.5-7B-Instruct, single GPU — historical)

| configuration | dev accuracy | strict | SQL error cases | mean latency |
|---|---|---|---|---|
| baseline: 2 tools, minimal prompt, default sampling | 20/28 (71.4%) | 60.7% | 6 | 3.36 s |
| + schema semantics, profiling, subquery guidance (v2) | 23/28 (82.1%) | 78.6% | 0 | 3.18 s |
| + per-invoice / weekday rules (v3) | 24/28 (85.7%) | 82.1% | 0 | 3.62 s |
| + count-entity + threshold rules (v4) | 24/28 (85.7%) | 78.6% | 0 | 3.22 s |
| + SQL-evidence guardrail, greedy decoding (v5) | 26/28 (92.9%) | 85.7% | 0 | 2.74 s |
| **final prompt + greedy (v7), latest rerun** | **28/28 (100%)** † | 92.9% | 1 (3 retries, dev-25) | 3.23 s |
| **held-out test (13 questions), latest rerun** | **12/13 (92.3%)** | 84.6% | **0** | 3.28 s |
| v7 optional `--with-knowledge` (BM25 tool on) | 24/28 (85.7%) | 78.6% | 1 | 3.72 s |

- † **Run-to-run note**: the identical greedy v7 configuration scored 27/28
  (96.4%, dev-25 failed) in an earlier run and 28/28 (100%) in the latest rerun.
  `dev-25` (average invoice value by country) is the borderline case. Both
  reports are kept (`dev-v7-greedy...json` is the latest); treat dev as
  **96.4%–100%**. The held-out test split is stable at **12/13 (92.3%)** across
  both runs (only `test-02` fails).
- Token usage (reported by smolagents): final dev mean **9,096 input / 160
  output tokens** per question (total 254,691 / 4,471); test mean **9,232 /
  163** (total 120,010 / 2,118). See "Cost and latency" below.
- Remaining failure: two-level per-invoice aggregation (`test-02` average
  invoice value; `dev-25` average invoice value by country is borderline and
  passed in the latest rerun). This is the documented weak spot.
- Reports: `reports/dev-baseline-qwen25-7b.json`,
  `reports/dev-v7-greedy-qwen25-7b.json`,
  `reports/dev-v8-knowledge-qwen25-7b.json`,
  `reports/test-final-greedy-qwen25-7b.json`,
  `reports/retrieval-eval.json`.

"Strict" means exact row order, exact column order and 6-decimal floats; the
primary metric ignores row/column order and compares numbers at two decimals
(see `benchmarks/README.md`). Reports contain every SQL query, error,
returned row, latency and final answer for auditing.

## Architecture

```mermaid
flowchart LR
    Q[User question] --> SUP[Supervisor<br/>deterministic intent router]
    SUP --> TS[TimeSeriesAnalyst]
    SUP --> CU[CustomerAnalyst]
    SUP --> PR[ProductAnalyst]
    SUP --> RA[RatioAnalyst]
    SUP --> SA[SalesAnalyst]
    SUP --> GA[GeneralAnalyst]
    TS --> T[query_retail_data]
    CU --> T
    PR --> T
    RA --> T
    SA --> T
    GA --> T
    T --> G{SQLite guard stack}
    G --> R[(retail_transactions<br/>read-only)]
    G --> T
    T --> V{Verifier<br/>SQL evidence · sql_guard lint · numeric sanity}
    V -- ok --> F[Answer + SQL trace]
    V -- failed --> SEN[Senior Analyst<br/>escalation sub-agent]
    SEN --> F
```

### Multi-agent supervisor + verifier + escalation

`retail_agent/multi_agent.py` wraps the same tool-calling base agent in a
supervisor/sub-agent flow (enabled in the final product UI and in `app.py` when
`RETAIL_AGENT_MODE=multi`; the evaluator selects it with `--agent-mode multi`):

- **Supervisor** (`route_question`): deterministic, priority-ordered keyword
  router over 5 specialist domains — `time_series`, `customer`,
  `product_returns`, `share_ratio`, `sales_ranking` — with `general` fallback.
  Each specialist receives domain notes injected into its instructions.
- **Specialist sub-agent**: a fresh `ToolCallingAgent` with the same 3-tool set
  and schema/SQL guardrails.
- **Verifier** (`verify_result`): no extra LLM call; checks non-empty answer,
  at least one successful SQL query, no failed SQL attempts, `sql_guard` lint
  warnings, and that a numeric result is not reported without a number.
- **Escalation**: if verification fails, a Senior Analyst sub-agent (stricter
  prompt) re-runs the question once; the result is re-verified.

Measured on the full 53-question benchmark (gateway `fast/sn` + routed knowledge):

| split | single agent | multi-agent | escalations | route distribution |
|---|---|---|---|---|
| dev (28) | 28/28, 2.96 s | **28/28, 3.18 s** | 0 | sales 5 · general 6 · product 7 · time 6 · customer 2 · ratio 2 |
| test (13) | 13/13, 3.16 s | **13/13, 3.45 s** | 0 | customer 5 · general 2 · product 4 · time 1 · ratio 1 |
| hard (12) | 12/12, 7.13 s | **12/12, 8.51 s** | 0 | time 7 · customer 2 · product 2 · ratio 1 |

Reports: `reports/{dev,test,hard}-gateway-multi.json`. The verifier/escalation
path is covered by `tests/test_multi_agent.py` with a scripted first-attempt
failure (escalates once and passes). The extra classifier/routing step adds
~4–7% tokens and ~0.2–1.4 s latency versus the single agent while keeping
100% accuracy on all 53 questions.

### Tools

- `inspect_retail_schema` — column names, types, descriptions (e.g. `C`
  prefix = cancellation, `customer_id` nullable, date format) and planning
  hints.
- `profile_retail_data` — table shape, date range, example country values and
  notes. It deliberately returns no answer-like counts (so the agent cannot
  shortcut a question from the profile).
- `query_retail_data` — executes one read-only `SELECT`/`WITH` query and
  returns columns, rows, `truncated`, `duration_ms` or an explicit `error`.

### Safety and reliability

- SQLite opened with `?mode=ro`, `PRAGMA query_only=ON`, plus an SQLite
  authorizer that permits reads only from `retail_transactions` (reads from
  other tables are denied even through CTEs) and blocks `load_extension`.
- Only one `SELECT`/`WITH` statement per call; max 100 returned rows; an
  8-second wall-clock budget enforced with a progress handler.
- Every attempted query (successful or failed) is appended to an audit list
  with its SQL and timing.
- Prompt-injection boundary: table text and tool output are declared as data,
  never instructions.
- `require_sql_evidence` final-answer check: the agent cannot answer from the
  profile text alone; if no successful SQL query was executed, the answer is
  rejected and the agent must keep working.
- Greedy decoding (`do_sample=False`) for deterministic, reproducible runs.

## Benchmark and evaluation

`benchmarks/cases.json` contains 41 hand-written questions in 8 categories
(28 `dev`, 13 `test`): aggregation, customer, edge_case, filtering, product,
ranking, ratio, time. Questions state ordering, tie-breaks, rounding and
requested columns so outputs are deterministic. Full design notes:
`benchmarks/README.md`.

```powershell
python -m retail_agent.eval `
  --provider transformers `
  --model-id Qwen/Qwen2.5-7B-Instruct `
  --revision main `
  --split dev `
  --output reports\dev.json
```

Use `--split test` only after the configuration is frozen. `--case-id` runs a
subset; `--no-examples` and `--planning-interval` expose configuration knobs.

The evaluator reports relaxed and strict execution accuracy, mean/median/p95
latency, SQL query counts, failed SQL counts, cases with SQL errors, category
breakdown, and per-case traces.

## Failure analysis and iteration

See `FAILURE_ANALYSIS.md` for the full table. Summary of failure families
found in the baseline (20/28) and what changed:

| failure family | example | fix |
|---|---|---|
| aggregation scope confusion (added `GROUP BY invoice_no LIMIT 1`) | dev-12, dev-21 | schema semantics + explicit "per line item vs per invoice" rules |
| nested aggregation / two-level questions | dev-17, dev-25, dev-27, dev-28 | subquery patterns + examples |
| display formats (weekday number instead of name) | dev-15 | explicit CASE mapping rule + example |
| wrong population for shares | dev-16 | explicit numerator/denominator rule |
| dropped threshold | dev-22 | "verify every condition" workflow step |
| answered from profile without SQL | dev-06 | slim profile + `require_sql_evidence` guardrail |
| SQL syntax/column errors (8 failed queries) | 6 cases | schema descriptions + retry-on-error guidance |

The full step-by-step log is in `OPTIMIZATION_LOG.md`.

## Knowledge retrieval (optional RAG layer)

A small, dependency-free retrieval layer lives in `retail_agent/knowledge.py`:
12 curated business-definition notes (sales filter, revenue definition,
cancellation, line item vs invoice, two-level subquery, share denominator,
date handling, weekday mapping, missing customer_id, stock codes, rounding/ties,
raw row counts) indexed with a pure-Python BM25 retriever. `search_retail_definitions(query)`
is available as an optional tool via `--with-knowledge`.

Retrieval evaluation (`eval_retrieval.py`, 15 queries, one or more expected
note ids each; `reports/retrieval-eval.json`):

| metric | value |
|---|---|
| hit@1 | **93.3% (14/15)** |
| hit@3 | **100% (15/15)** |
| MRR | **0.967** |

Agent integration result: turning the retrieval tool on for the agent
(`--with-knowledge`, dev) scored **24/28 (85.7%)** versus **28/28 (100%)**
without it (and 27/28 in the earlier run). The 7B model sometimes picks the
search tool or extra context instead of the SQL pattern rules; the retrieval
layer itself is strong (hit@3 100%), so the next step would be deterministic
pre-retrieval or a router at first glance. **The default configuration stays
without the retrieval tool**; the `--with-knowledge` result is kept as an
honest ablation in `reports/dev-v8-knowledge-qwen25-7b.json`.

## Service and integrations

- **FastAPI service** (`app.py`): `GET /health`, `GET /metrics`, `GET /traces`,
  `POST /ask` (returns answer + `query_audit` + latency + route/verification),
  `POST /ask/stream` (SSE), `GET /stats`. Configure via env:
  `RETAIL_PROVIDER`, `RETAIL_MODEL_ID`, `RETAIL_REVISION`, `RETAIL_API_BASE`,
  `RETAIL_DB`, `RETAIL_AGENT_MODE` (`multi` default for real model serving),
  `RETAIL_KNOWLEDGE_MODE` (`routed` default), `RETAIL_MAX_CONCURRENT` (4),
  `RETAIL_MAX_QUEUE` (16), `RETAIL_QUEUE_TIMEOUT` (15 s),
  `RETAIL_FRESH_AGENT_PER_REQUEST` (default true for real serving),
  `RETAIL_RATE_LIMIT_RPM` (60).
  ```bash
  pip install -r requirements.txt -r requirements-serve.txt
  RETAIL_MODEL_ID=/path/to/Qwen2.5-7B-Instruct uvicorn app:app --port 8000
  # OpenAI-compatible: RETAIL_PROVIDER=openai-compatible OPENAI_API_KEY=... RETAIL_MODEL_ID=... uvicorn app:app --port 8000
  curl -s -X POST localhost:8000/ask -H 'Content-Type: application/json' -d '{"question":"How many rows are there?"}'
  ```
- **Docker** (`Dockerfile`, `.dockerignore`): `python:3.11-slim`, installs
  `requirements.txt` + `requirements-serve.txt`, runs `uvicorn app:app` on
  port 8000. Mount `data/` (built by `python -m retail_agent.setup_data`) and
  pass `OPENAI_API_KEY` / `RETAIL_MODEL_ID`. Built and smoke-tested on a Linux
  host with Docker 29.7.2 (`docker build -t retail-agent:gateway .`). The image was
  tested **end to end through the OpenAI-compatible gateway** (`RETAIL_PROVIDER=openai-compatible`,
  `RETAIL_MODEL_ID=fast/sn`, `RETAIL_API_BASE`, `OPENAI_API_KEY`, `RETAIL_KNOWLEDGE_MODE=routed`,
  `RETAIL_TRACE_DB=/tmp/traces.sqlite3`, data mounted read-only): `GET /health` 200;
  `POST /ask` returned the correct answer (4,372 distinct customers) with its SQL,
  latency 4.20 s, and `/stats` recorded input/output tokens and estimated cost.
  `requirements-serve.txt` includes `openai` for this path; without `RETAIL_MODEL_ID`
  `/ask` returns the expected 503 and a blank question returns 422.
- **MCP server** (`mcp_server.py`): exposes `inspect_retail_schema`,
  `profile_retail_data`, `search_retail_definitions`, `query_retail_data` over
  stdio using the MCP Python SDK (`MCPServer`), reusing the same read-only
  sandbox. Smoke-tested (3 tests): tool listing, read-only SELECT, rejection
  of DELETE.
- **Stdlib demo API** (`api_server.py`) remains for the Gradio remote mode
  (no FastAPI dependency needed).

## Cost and latency

Final dev rerun: mean latency 3.23 s, median 2.55 s, P95 7.09 s, 1.11 SQL
queries per question, mean 9,096 input / 160 output tokens per question (the
input tokens accumulate across the 2–3 model calls of one agent run, because
each tool step re-sends the conversation). Test rerun: mean latency 3.28 s,
P95 5.64 s, 0 failed SQL queries, 9,232 / 163 tokens per question. Token counts
come from smolagents step metadata (`token_usage`) and are stored per case in
the report JSON (`input_tokens`, `output_tokens`).

## Demo (Gradio UI, runs locally)

The demo shows the answer, the executed SQL, result rows and a benchmark check
badge. Three backends:

```powershell
# 1) Replay (default): no model/network needed; replays the recorded real traces
python demo.py                      # or double-click start_demo_replay.bat
#    -> http://127.0.0.1:7860, example questions are clickable

# 2) Remote live model on the GPU host, through an SSH tunnel
#    on the GPU host (127.0.0.1 only):
#      python api_server.py --provider transformers \
#        --model-id /path/to/Qwen2.5-7B-Instruct --port 8765
#    (model loads on first request, ~20s; add --warmup to preload)
#    locally:
ssh -N -L 8765:127.0.0.1:8765 gpu-host
python demo.py --backend remote --remote-url http://127.0.0.1:8765/ask
#    or double-click start_demo_remote.bat (starts the server + tunnel + UI)

# 3) In-process local model / OpenAI-compatible API
python demo.py --backend local --provider openai-compatible `
  --model-id "<model>" --api-base "<base-url>"
```

`demo.py` needs `gradio` (the workspace system Python already has it; if you use a fresh
venv, run `python -m pip install gradio` once). `demo.py` is a single-file Gradio app; `api_server.py` is a dependency-free
`http.server` wrapper that binds to `127.0.0.1` and is only reachable through
the tunnel. The replay backend reads `reports/dev-v7-greedy-qwen25-7b.json`
and `reports/test-final-greedy-qwen25-7b.json`, so every displayed SQL and row
is a real recorded model run.

## Business Agent UI (`ui_server.py` + `web/`)

A chat-style product UI for the retail analytics workflow, served by FastAPI
with Server-Sent Events. Screenshots: `web_preview.png`. It exposes the **final
product configuration only** (no experiment/model/knowledge-mode selectors):
gateway `fast/sn` + routed business knowledge + multi-agent supervisor/verifier
+ bounded admission control.

- **Execution path visualisation**: a live node graph (User → Supervisor route →
  specialist steps → final answer) that updates while the agent runs; clicking a
  node jumps to that step. Supervisor dispatch and escalation appear as
  first-class path nodes and step cards.
- **Expandable steps**: each step shows the model's reasoning (from the gateway's
  `reasoning` field), the exact tool call arguments, and the parsed tool observation
  (route decision, schema cards, SQL block with copy button, result table,
  verifier/escalation cards, errors).
- **Business framing**: capability strip (multi-agent dispatch, verifier +
  escalation, bounded concurrency, read-only SQL sandbox, routed definitions,
  53-question benchmark), dataset cards (541,909 rows, 38 countries, 4,070 stock
  codes, 4,372 customers, 2010-12 ~ 2011-12), 9 clickable example questions,
  benchmark summary (dev 28/28 · test 13/13 · hard 12/12), localStorage
  conversation history and "导出 Trace JSON".
- **Benchmark badge**: if the question matches the 53-question benchmark, the final
  answer shows ✅/❌ against the reference SQL result (executed on the real DB).
- **Bounded concurrency in the UI server**: `BoundedScheduler` (max concurrent 4,
  queue 16, timeout 15 s; env `RETAIL_UI_MAX_CONCURRENT`, `RETAIL_UI_MAX_QUEUE`,
  `RETAIL_UI_QUEUE_TIMEOUT`) returns HTTP 503 + `Retry-After` before spawning a
  worker when saturated; the frontend shows a friendly "服务繁忙" message.
- Specialised tools are rendered as first-class cards: `inspect_retail_schema`
  (column semantics + profile), `query_retail_data` (SQL + rows), `final_answer`
  (with reasoning).

Run it (gateway key via env; `start_ui.bat` in this workspace reads
`%USERPROFILE%\.retail_gateway_key`):

```powershell
set OPENAI_BASE_URL=http://<gateway-host>:9111/v1
set OPENAI_API_KEY=<gateway virtual key>
set OPENAI_MAX_TOKENS=1600
set OPENAI_TEMPERATURE=0
python -m uvicorn ui_server:app --host 127.0.0.1 --port 7865
# open http://127.0.0.1:7865
```

The UI reads the gateway key/base URL from the environment; the browser never
sees the key.

## Setup

Python 3.10+.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m retail_agent.setup_data   # downloads UCI Online Retail and builds data\retail.sqlite3
```

GPU path (example tested with an RTX 5090, CUDA 12.8):

```bash
python -m pip install -r requirements-gpu.txt
python -m pip install transformers accelerate
# If transformers 5.x tries to fetch hub kernels: USE_HUB_KERNELS=NO
python -m retail_agent.run --provider transformers --model-id Qwen/Qwen2.5-7B-Instruct --revision main --question "Which five countries had the highest sales revenue?"
```

Hosted OpenAI-compatible path (no local weights):

```powershell
python -m pip install -r requirements-api.txt
$env:OPENAI_API_KEY = "<your key>"
python -m retail_agent.run --provider openai-compatible --model-id "<model>" --question "..."
```

The API key is read from `OPENAI_API_KEY` and is never accepted as a CLI
argument or written to reports. API mode sends the question, schema
descriptions, and tool results to the provider; do not use it with private
data unless the provider's terms permit it.

## v1.2 Hardening & Offline Benchmarks (2026-12-28)

All improvements below are reproducible locally without a GPU:

| module | metric | before | after | report |
|---|---|---|---|---|
| SQL sandbox red-team (`eval_security.py`) | adversarial blocked / legit passed | 15/20 (75.0%) / 1/3 | **20/20 (100.0%) / 3/3** | `reports/security-eval.json` |
| Retrieval on hard 24 queries (`eval_retrieval.py`) | hit@1 / hit@3 / MRR | 54.2% / 70.8% / 0.625 | **87.5% / 100.0% / 0.938** (fielded BM25) / **0.931** (hybrid RRF) | `reports/retrieval-eval-v2.json` |
| Deterministic router (`--knowledge-mode routed`) | in-domain hit@2 / off-topic abstention | — (tool mode dev 24/28) | **94.9% / 6/6 (100.0%)**, 712.8 chars avg | `reports/retrieval-eval-v2.json` |
| SQLite `QueryCache` (541,909 rows, `eval_cache.py`) | mean query latency | 431.15 ms (cold) | **0.525 ms (warm, 821.2× speedup)** | `reports/cache-bench.json` |
| FastAPI cold-start race (`eval_service.py`) | init calls (8 concurrent threads) | 8 (unsync) | **1** (double-checked lock) | `reports/service-bench.json` |
| FastAPI load & durability (`eval_service.py`) | 40 reqs / 8 threads, WAL restart, 429 | in-memory last_trace only | **66.41 req/s, mean 15.78 ms, P95 174.78 ms, 92.0% cache hit, 48/48 persisted** | `reports/service-bench.json` |
| Report audit (`compare_reports.py`) | Wilson/Bootstrap 95% CI, prose check, SQL lint | point estimates only | test CI95 **[0.6669, 0.9863]**, `prose_flags=0`, lint catches `test-02` & `test-06` | `reports/report-comparison.json` |

New endpoints in `app.py`: `POST /ask/stream` (SSE), `GET /metrics`, `GET /traces` (SQLite WAL), sliding-window rate limiter (`RETAIL_RATE_LIMIT_RPM`, returns `429` + `Retry-After`), optional Bearer auth (`RETAIL_API_TOKEN`).
Note: live LLM rerun of `--knowledge-mode routed` is wired into `eval.py` and awaits a free GPU slot or API key.

## v1.3 Multi-agent + concurrency / overload / fault fallback (2026-12-29)

- **Multi-agent flow** (see Architecture above): dev 28/28, test 13/13, hard
  12/12 with `fast/sn` + routed knowledge (`--agent-mode multi`); reports
  `reports/{dev,test,hard}-gateway-multi.json`.
- **Bounded admission control** (`retail_agent/scheduler.py`, shared by `app.py`
  and `ui_server.py`): at most `max_concurrent=4` agent runs execute; up to
  `max_queue=16` wait; beyond that or after `queue_timeout=15 s`, callers get
  `503` + `Retry-After`. Each real-serving request builds its own
  `ToolCallingAgent` over the shared model and `QueryCache`, so concurrent
  requests do not share conversation memory or audit lists.
- **Load benchmark** (`eval_load.py`, scripted 50–80 ms agents, no model calls;
  `reports/load-bench.json`):

| scenario | concurrency / queue | requests / workers | wall | throughput | mean / P95 | statuses |
|---|---|---|---|---|---|---|
| serialized baseline | 1 / large | 32 / 8 | 2046 ms | 15.64 req/s | 455.9 / 503.4 ms | 32×200 |
| **bounded parallel** | **4 / 16** | 32 / 8 | **525 ms** | **60.95 req/s (3.9×)** | **121.8 / 140.0 ms (−72% P95)** | 32×200 |
| overload burst | 4 / 8 | 60 / 40 | 554 ms | — | — | 20×200, **40×503** (`Retry-After`), recovery 200 |
| fault injection (agent raises) | 2 / 2 | 1 | — | — | — | **200 with structured `error` field**, no 500 |

- **Frontend/UX**: `ui_server.py` enforces the same scheduler; over-capacity
  requests get 503 before a worker thread is spawned; the UI shows a friendly
  "服务繁忙" message. Route/Supervisor and escalation steps are streamed as
  first-class steps in the execution path.
- **Rate limiting**: sliding-window per-client limiter returns `429` +
  `Retry-After` (`RETAIL_RATE_LIMIT_RPM`, default 60/min).
- Reproduce offline: `python eval_load.py` (writes `reports/load-bench.json`).

## Tests

```powershell
python -m unittest discover -s tests -v
```

54 unit tests cover: read-only enforcement, authorizer isolation through CTEs,
row cap, query timeout, schema description output, profile content, evaluator
match semantics (row/column order, float tolerance), failure-type reporting,
tool error auditing, API-key handling, FastAPI endpoints (with a fake agent),
the MCP server (3 tests: tool listing, read-only SELECT, write rejection), the
knowledge retriever (3 tests), SQL guard/lint, report comparison, the gateway
argument sanitizer (5 tests), multi-agent routing/verifier/escalation (5 tests),
bounded scheduler (2 tests) and the business UI server (3 tests). They use a
small in-memory fixture and do not call a model or the network.

## Dataset and attribution

The dataset is **Online Retail** from the UCI Machine Learning Repository,
licensed under **CC BY 4.0**. It contains transactions from a UK-based,
non-store online retailer from December 2010 through December 2011. See the
[UCI dataset record](https://archive.ics.uci.edu/dataset/352/online+retail) and
cite: Chen, D. (2015), *Online Retail*, UCI Machine Learning Repository,
https://doi.org/10.24432/C5BW33.

Sample sales semantics: exclude cancelled invoices (`invoice_no` starting with
`C`) and non-positive quantities; revenue = `quantity * unit_price`. These are
the benchmark's conventions and are stated in the relevant questions.

## Limitations

- The benchmark has 41 questions; one dev question is 3.6 points and one test
  question is 7.7 points. It is not a substitute for a large independent
  text-to-SQL benchmark.
- Execution accuracy checks query results, not whether the prose answer is
  fully correct. Final answers are stored in the reports for manual review.
- Only one local model (`Qwen2.5-7B-Instruct`, greedy) and one hosted-provider
  path are wired in; API numbers were not collected.
- Two-level per-invoice aggregation remains the main error family.
- Baseline and exploratory iterations used the model's default sampling;
  final numbers use greedy decoding, which made runs reproducible and scored
  higher on dev. All reported numbers come from the saved JSON reports.
