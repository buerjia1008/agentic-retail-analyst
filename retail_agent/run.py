import argparse
import json
from pathlib import Path

from retail_agent.agent import build_agent
from retail_agent.model_factory import build_model


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATABASE_PATH = PROJECT_ROOT / "data" / "retail.sqlite3"


def main():
    parser = argparse.ArgumentParser(
        description="Ask the local analytics agent a question about retail transactions."
    )
    parser.add_argument(
        "--model-id",
        required=True,
        help="Local model path, Hugging Face model ID, or API model ID.",
    )
    parser.add_argument(
        "--provider",
        choices=("transformers", "openai-compatible"),
        default="transformers",
    )
    parser.add_argument("--revision", default="main")
    parser.add_argument("--api-base")
    parser.add_argument("--question", required=True)
    parser.add_argument("--database", type=Path, default=DATABASE_PATH)
    args = parser.parse_args()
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
    agent, query_audit = build_agent(model, args.database)
    answer = agent.run(args.question)
    print(json.dumps(
        {
            "question": args.question,
            "answer": answer,
            "query_audit": query_audit,
            "provider": args.provider,
            "model_id": args.model_id,
            "requested_revision": args.revision if args.provider == "transformers" else None,
            "resolved_revision": getattr(
                getattr(getattr(model, "model", None), "config", None),
                "_commit_hash",
                None,
            ),
        },
        ensure_ascii=False,
        indent=2,
        default=str,
    ))


if __name__ == "__main__":
    main()
