import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from retail_agent.agent import build_agent
from retail_agent.evaluation import evaluate_agent, load_cases
from retail_agent.model_factory import build_model


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATABASE_PATH = PROJECT_ROOT / "data" / "retail.sqlite3"
CASES_PATH = PROJECT_ROOT / "benchmarks" / "cases.json"


def _filter_cases(cases, case_ids):
    if not case_ids:
        return cases
    wanted = set(case_ids)
    selected = [case for case in cases if case["id"] in wanted]
    if len(selected) != len(wanted):
        missing = sorted(wanted - {case["id"] for case in selected})
        raise SystemExit(f"Unknown case id(s): {', '.join(missing)}")
    return selected


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate SQL execution accuracy on a labeled question set."
    )
    parser.add_argument("--model-id", required=True)
    parser.add_argument(
        "--provider",
        choices=("transformers", "openai-compatible"),
        default="transformers",
    )
    parser.add_argument("--revision", default="main")
    parser.add_argument("--api-base")
    parser.add_argument("--split", choices=("dev", "test", "hard"), default="test")
    parser.add_argument("--database", type=Path, default=DATABASE_PATH)
    parser.add_argument("--cases", type=Path, default=CASES_PATH)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "reports" / "latest.json")
    parser.add_argument(
        "--case-id",
        action="append",
        default=[],
        help="Run only the given case id. Repeat the flag to run several cases.",
    )
    parser.add_argument(
        "--planning-interval",
        type=int,
        default=None,
        help="Enable smolagents planning with the given step interval (e.g. 1).",
    )
    parser.add_argument(
        "--no-examples",
        action="store_true",
        help="Omit the SQL pattern examples from the agent instructions.",
    )
    parser.add_argument(
        "--with-knowledge",
        action="store_true",
        help="Add the BM25 business-definition search tool to the agent (alias for --knowledge-mode tool).",
    )
    parser.add_argument(
        "--knowledge-mode",
        choices=("none", "tool", "routed"),
        default=None,
        help="Knowledge strategy: none (default), tool (4th tool), or routed (deterministic top-2 injection).",
    )
    parser.add_argument(
        "--agent-mode",
        choices=("single", "multi"),
        default="single",
        help="single: one agent; multi: supervisor -> specialist sub-agent -> verifier -> optional escalation.",
    )
    args = parser.parse_args()
    knowledge_mode = args.knowledge_mode or ("tool" if args.with_knowledge else "none")
    if not args.database.is_file():
        parser.error(f"Database not found: {args.database}. Run python -m retail_agent.setup_data first.")

    try:
        model = build_model(
            args.provider,
            args.model_id,
            revision=args.revision,
            api_base=args.api_base,
        )
    except ValueError as error:
        parser.error(str(error))
    agent, query_audit = build_agent(
        model,
        args.database,
        include_examples=not args.no_examples,
        planning_interval=args.planning_interval,
        knowledge_mode=knowledge_mode,
    )
    cases = _filter_cases(load_cases(args.cases, args.split), args.case_id)
    if args.agent_mode == "multi":
        from retail_agent.multi_agent import evaluate_multi_agent
        result = evaluate_multi_agent(model, args.database, cases, knowledge_mode=knowledge_mode, include_examples=not args.no_examples)
    elif knowledge_mode == "routed":
        from retail_agent.evaluation import evaluate_routed_agent
        result = evaluate_routed_agent(model, args.database, cases, include_examples=not args.no_examples, planning_interval=args.planning_interval)
    else:
        result = evaluate_agent(agent, query_audit, args.database, cases)
    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "provider": args.provider,
        "model_id": args.model_id,
        "requested_revision": args.revision if args.provider == "transformers" else None,
        "resolved_revision": getattr(
            getattr(getattr(model, "model", None), "config", None),
            "_commit_hash",
            None,
        ),
        "split": args.split,
        "decoding": "greedy (do_sample=False)" if args.provider == "transformers" else "provider default",
        "case_ids": [case["id"] for case in cases],
        "metric": (
            "Execution accuracy: the multiset of generated query rows equals the "
            "reference query rows, ignoring row order and column order, with "
            "numeric values compared at two-decimal precision."
        ),
        "agent_config": {
            "framework": "smolagents.ToolCallingAgent",
            "max_steps": getattr(agent, "max_steps", None),
            "planning_interval": getattr(agent, "planning_interval", None),
            "include_examples": not args.no_examples,
            "include_knowledge": knowledge_mode == "tool",
            "knowledge_mode": knowledge_mode,
            "agent_mode": args.agent_mode,
            "final_answer_checks": ["require_sql_evidence"],
            "tools": sorted(getattr(agent, "tools", {}).keys()),
        },
        **result,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    print(
        f"Execution accuracy: {result['passed_count']}/{result['case_count']} "
        f"({result['execution_accuracy']:.1%})"
    )
    print(
        f"Strict accuracy: {result['strict_passed_count']}/{result['case_count']} | "
        f"mean latency {result['mean_latency_ms']} ms | "
        f"SQL errors in {result['cases_with_sql_errors']} case(s)"
    )
    for category, bucket in result["category_breakdown"].items():
        print(
            f"  {category}: {bucket['passed_count']}/{bucket['case_count']}"
        )
    print(f"Report: {args.output}")


if __name__ == "__main__":
    main()
