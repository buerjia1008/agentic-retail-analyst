"""Local Gradio demo for the Agentic Retail Analyst.

Three backends:
  replay   - default; no model or network needed. Replays the recorded real
             model traces from reports/ (instant, good for a quick look).
  remote   - calls api_server.py (running on a GPU host) through an SSH tunnel:
               ssh -N -L 8765:127.0.0.1:8765 gpu-host
               python demo.py --backend remote --remote-url http://127.0.0.1:8765/ask
  local    - runs the agent in-process; requires smolagents and either an
             OpenAI-compatible API key (OPENAI_API_KEY) or a local model path:
               python demo.py --backend local --model-id /path/to/Qwen2.5-7B-Instruct
"""
import argparse
import json
import time
import urllib.request
from pathlib import Path

import gradio as gr

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_REPORTS = [
    PROJECT_ROOT / "reports" / "dev-v7-greedy-qwen25-7b.json",
    PROJECT_ROOT / "reports" / "test-final-greedy-qwen25-7b.json",
]
BENCHMARK_PATH = PROJECT_ROOT / "benchmarks" / "cases.json"

STATE = {"backend": "replay", "index": {}, "args": None, "agent": None, "audit": None}


def _load_replay_index(paths):
    index = {}
    for path in paths:
        if not path.exists():
            continue
        report = json.loads(path.read_text(encoding="utf-8"))
        split = report.get("split")
        for case in report.get("cases", []):
            index[case["question"].strip().lower()] = {
                "id": case["id"],
                "split": split,
                "question": case["question"],
                "answer": case.get("agent_answer"),
                "queries": case.get("executed_queries", []),
                "passed": case.get("passed"),
                "latency_ms": case.get("latency_ms"),
                "expected_rows": case.get("expected_rows"),
                "actual_rows": case.get("actual_rows"),
                "error": case.get("error"),
                "failure_type": case.get("failure_type"),
            }
    return index


def _benchmark_questions():
    if not BENCHMARK_PATH.exists():
        return []
    cases = json.loads(BENCHMARK_PATH.read_text(encoding="utf-8"))
    # Show a mix: top countries, average invoice value, weekday, two-level count.
    wanted = ["dev-01", "dev-12", "dev-15", "dev-17", "dev-27", "test-07"]
    by_id = {case["id"]: case for case in cases}
    return [by_id[case_id]["question"] for case_id in wanted if case_id in by_id]


def _rows_to_markdown(rows, limit=10):
    if not rows:
        return "（无结果行）"
    headers = list(rows[0].keys())
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in rows[:limit]:
        lines.append("| " + " | ".join(str(row.get(header, "")) for header in headers) + " |")
    if len(rows) > limit:
        lines.append(f"\n… 共 {len(rows)} 行，仅显示前 {limit} 行")
    return "\n".join(lines)


def _sql_summary(queries):
    if not queries:
        return "（没有执行 SQL）"
    blocks = []
    for index, item in enumerate(queries, start=1):
        status = "错误" if "error" in item else f"{item.get('row_count', 0)} 行 / {item.get('duration_ms', '?')} ms"
        blocks.append(f"-- 第 {index} 次执行（{status}）\n{item.get('sql', '')}")
    return "\n\n".join(blocks)


def _find_benchmark_case(question):
    if not BENCHMARK_PATH.exists():
        return None
    cases = json.loads(BENCHMARK_PATH.read_text(encoding="utf-8"))
    normalized = question.strip().lower()
    for case in cases:
        if case["question"].strip().lower() == normalized:
            return case
    return None


def _relaxed_match(actual_rows, expected_rows):
    def key(rows):
        keys = []
        for row in rows:
            values = []
            for value in row.values():
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    values.append(("num", round(float(value), 2)))
                else:
                    values.append(("str", str(value)))
            keys.append(tuple(sorted(values)))
        return sorted(keys)

    return key(actual_rows) == key(expected_rows)


def _check_against_benchmark(question, actual_rows):
    case = _find_benchmark_case(question)
    if case is None:
        return "— 自由提问（不在 41 题评测集内）"
    try:
        import sqlite3

        connection = sqlite3.connect(f"file:{PROJECT_ROOT / 'data' / 'retail.sqlite3'}?mode=ro", uri=True)
        connection.row_factory = sqlite3.Row
        try:
            expected = [
                dict(row) for row in connection.execute(case["reference_sql"]).fetchall()
            ]
        finally:
            connection.close()
    except Exception:  # noqa: BLE001 - report file may not exist locally
        return f"— 评测题 {case['id']}（本地缺少数据库，无法核对）"
    if actual_rows is None:
        return f"❌ 评测题 {case['id']}：未执行成功 SQL"
    passed = _relaxed_match(actual_rows, expected)
    return f"{'✅' if passed else '❌'} 评测题 {case['id']}：{'与参考答案一致' if passed else '与参考答案不一致'}"


def _render(record):
    answer = record.get("answer") or "（模型未返回答案）"
    meta_parts = []
    if record.get("id"):
        meta_parts.append(f"题目 ID：`{record['id']}`（{record.get('split', '?')}）")
    if record.get("latency_ms") is not None:
        meta_parts.append(f"延迟：{record['latency_ms']} ms")
    if record.get("passed") is not None:
        meta_parts.append(f"执行准确率：{'✅ 通过' if record['passed'] else '❌ 未通过'}")
    if record.get("error"):
        meta_parts.append(f"错误：{record['error']}")
    meta = " ｜ ".join(meta_parts)
    if record.get("note"):
        meta = (meta + " ｜ " if meta else "") + record["note"]
    rows = record.get("rows")
    return (
        answer,
        _sql_summary(record.get("queries") or []),
        _rows_to_markdown(rows or []),
        meta,
    )


def _run_replay(question):
    index = STATE["index"]
    record = index.get(question.strip().lower())
    if record is None:
        return _render(
            {
                "answer": "当前是 **回放演示模式**：只包含已保存评测报告里的 41 道题。请点击下方示例问题；"
                "要自由提问请切换实时模型模式（见 README 的 Demo 章节）。",
                "queries": [],
                "rows": [],
                "note": "未匹配到评测题",
            }
        )
    queries = record.get("queries") or []
    last_success = None
    for item in reversed(queries):
        if "error" not in item and "rows" in item:
            last_success = item
            break
    return _render(
        {
            "id": record["id"],
            "split": record.get("split"),
            "answer": record.get("answer"),
            "queries": queries,
            "rows": None if last_success is None else last_success.get("rows"),
            "latency_ms": record.get("latency_ms"),
            "passed": record.get("passed"),
            "error": record.get("error"),
        }
    )


def _post_remote(question, url):
    body = json.dumps({"question": question}).encode("utf-8")
    request = urllib.request.Request(
        url, data=body, headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(request, timeout=900) as response:
        return json.loads(response.read().decode("utf-8"))


def _run_local(question):
    from retail_agent.agent import build_agent
    from retail_agent.model_factory import build_model

    args = STATE["args"]
    if STATE["agent"] is None:
        if args.model_id is None:
            raise gr.Error("本地模式需要 --model-id（本地模型路径或 API 模型名）。")
        model = build_model(
            args.provider,
            args.model_id,
            revision=args.revision,
            api_base=args.api_base,
        )
        STATE["agent"], STATE["audit"] = build_agent(model, PROJECT_ROOT / "data" / "retail.sqlite3")
    STATE["audit"].clear()
    started = time.perf_counter()
    answer = STATE["agent"].run(question)
    latency_ms = round((time.perf_counter() - started) * 1000, 2)
    return {
        "answer": answer,
        "queries": STATE["audit"].copy(),
        "latency_ms": latency_ms,
        "error": None,
    }


def run_question(question):
    question = (question or "").strip()
    if not question:
        return "请输入问题。", "", "", ""
    backend = STATE["backend"]
    try:
        if backend == "replay":
            return _run_replay(question)
        if backend == "remote":
            payload = _post_remote(question, STATE["args"].remote_url)
        else:
            payload = _run_local(question)
    except Exception as exc:  # noqa: BLE001
        return (f"运行失败：{type(exc).__name__}: {exc}", "", "", "")
    queries = payload.get("queries") or payload.get("query_audit") or []
    last_success = None
    for item in reversed(queries):
        if "error" not in item and "rows" in item:
            last_success = item
            break
    record = {
        "answer": payload.get("answer"),
        "queries": queries,
        "rows": None if last_success is None else last_success.get("rows"),
        "latency_ms": payload.get("latency_ms"),
        "error": payload.get("error"),
    }
    verdict = _check_against_benchmark(question, record["rows"])
    record["note"] = verdict
    return _render(record)


def build_ui():
    questions = _benchmark_questions()
    with gr.Blocks(title="Agentic Retail Analyst Demo") as demo:
        gr.Markdown(
            "# Agentic Retail Analyst — 零售数据分析 Agent\n"
            "自然语言 → 只读 SQL → 结果解读；每次回答都附带执行过的 SQL 和结果行。\n\n"
            f"当前后端：**{STATE['backend']}**（回放=读取真实评测报告；remote/local=实时调用模型）"
        )
        question = gr.Textbox(
            label="问题",
            placeholder="例如：Which five countries have the highest total sales revenue?",
            lines=2,
        )
        run_button = gr.Button("运行 Agent", variant="primary")
        if questions:
            gr.Examples(examples=[[q] for q in questions], inputs=[question], label="示例问题（点击直接运行）")
        answer = gr.Markdown(label="回答")
        sql = gr.Code(label="执行的 SQL 与返回行数", language="sql")
        rows = gr.Markdown(label="结果行")
        meta = gr.Markdown(label="运行信息")
        run_button.click(run_question, inputs=[question], outputs=[answer, sql, rows, meta])
        question.submit(run_question, inputs=[question], outputs=[answer, sql, rows, meta])
    return demo


def main():
    parser = argparse.ArgumentParser(description="Gradio demo for the retail analytics agent.")
    parser.add_argument("--backend", choices=("replay", "remote", "local"), default="replay")
    parser.add_argument("--report", type=Path, action="append", default=[])
    parser.add_argument("--remote-url", default="http://127.0.0.1:8765/ask")
    parser.add_argument("--provider", choices=("transformers", "openai-compatible"), default="transformers")
    parser.add_argument("--model-id")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--api-base")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="Create a Gradio share link (not recommended for private data).")
    args = parser.parse_args()

    report_paths = args.report or DEFAULT_REPORTS
    STATE["backend"] = args.backend
    STATE["args"] = args
    STATE["index"] = _load_replay_index(report_paths)
    demo = build_ui()
    demo.launch(server_port=args.port, share=args.share, inbrowser=True)


if __name__ == "__main__":
    main()
