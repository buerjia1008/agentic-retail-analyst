# Agentic Retail Analyst

![python](https://img.shields.io/badge/python-3.10%2B-blue) ![license](https://img.shields.io/badge/license-MIT-green) ![tests](https://github.com/buerjia1008/agentic-retail-analyst/actions/workflows/ci.yml/badge.svg) ![unit tests](https://img.shields.io/badge/unit%20tests-14%20passing-brightgreen) ![agent](https://img.shields.io/badge/agent-smolagents-orange)

A tool-calling analytics agent for the UCI Online Retail transaction dataset.
It inspects column semantics and dataset hints, writes read-only SQLite
queries, executes them through a sandboxed tool, and reports the executed SQL
and result trace so every answer can be verified.

The project is as much about **evaluation and reliability** as about the agent
itself: a 41-question benchmark, failure-driven iterations, a final-answer
guardrail, and a held-out test split.

## Results (Qwen2.5-7B-Instruct, single GPU)

| configuration | dev accuracy | strict | SQL error cases | mean latency |
|---|---|---|---|---|
| baseline: 2 tools, minimal prompt, default sampling | 20/28 (71.4%) | 60.7% | 6 | 3.36 s |
| + schema semantics, profiling, subquery guidance (v2) | 23/28 (82.1%) | 78.6% | 0 | 3.18 s |
| + per-invoice / weekday rules (v3) | 24/28 (85.7%) | 82.1% | 0 | 3.62 s |
| + count-entity + threshold rules (v4) | 24/28 (85.7%) | 78.6% | 0 | 3.22 s |
| + SQL-evidence guardrail, greedy decoding (v5) | 26/28 (92.9%) | 85.7% | 0 | 2.74 s |
| **final prompt + greedy (v7)** | **27/28 (96.4%)** | **89.3%** | 1 (two retries on dev-25) | **2.96 s** |
| **held-out test (13 questions)** | **12/13 (92.3%)** | **92.3%** | **0** | **3.05 s** |

- Combined over all 41 questions: **39/41 (95.1%)**; test split was run once
  after the final configuration was frozen.
- Remaining failures: two-level per-invoice aggregation (`dev-25` average
  invoice value by country, `test-02` average invoice value). This is the
  documented weak spot.
- Reports: `reports/dev-baseline-qwen25-7b.json`,
  `reports/dev-v7-greedy-qwen25-7b.json`,
  `reports/test-final-greedy-qwen25-7b.json`.

"Strict" means exact row order, exact column order and 6-decimal floats; the
primary metric ignores row/column order and compares numbers at two decimals
(see `benchmarks/README.md`). Reports contain every SQL query, error,
returned row, latency and final answer for auditing.

## Architecture

```mermaid
flowchart LR
    Q[User question] --> A[smolagents ToolCallingAgent]
    A --> S[inspect_retail_schema<br/>columns + meaning + planning hints]
    A --> P[profile_retail_data<br/>row count, date range, sample values]
    A --> T[query_retail_data]
    T --> G{SQLite guard stack}
    G --> R[(retail_transactions<br/>read-only)]
    G --> T
    A --> C{Final-answer guardrail}
    C -- no successful query --> A
    C -- query evidence present --> F[Answer + SQL trace]
```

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

## Tests

```powershell
python -m unittest discover -s tests -v
```

14 unit tests cover: read-only enforcement, authorizer isolation through CTEs,
row cap, query timeout, schema description output, profile content, evaluator
match semantics (row/column order, float tolerance), failure-type reporting,
tool error auditing, and API-key handling. They use a small in-memory fixture
and do not call a model or the network.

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
