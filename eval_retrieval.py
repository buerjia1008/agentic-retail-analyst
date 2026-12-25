"""Retrieval evaluation for the business-definition knowledge layer (BM25).

15 natural-language queries with one or more expected note ids. Reports hit@1,
hit@3 and mean reciprocal rank (MRR) and writes a JSON report.
"""
import argparse
import json
from pathlib import Path

from retail_agent.knowledge import search_definitions

PROJECT_ROOT = Path(__file__).resolve().parent

QUERIES = [
    ("How do I identify cancelled invoices?", ["cancellation"]),
    ("What filter applies to sales and revenue questions?", ["sales_filter"]),
    ("How is revenue calculated?", ["revenue_definition"]),
    ("What is the difference between a line item and an invoice?", ["line_item_vs_invoice"]),
    ("How do I compute average invoice value?", ["two_level_subquery"]),
    ("How to count invoices whose total value is above a threshold?", ["two_level_subquery"]),
    ("How should I compute a percentage share of revenue?", ["share_percentage"]),
    ("What format is invoice_date and how do I extract a month?", ["date_format"]),
    ("How do I get an English weekday name from invoice_date?", ["weekday"]),
    ("How should missing customer_id values be handled?", ["customer_nulls"]),
    ("What are non-product stock codes?", ["stock_code"]),
    ("How should results be rounded and ordered with ties?", ["rounding_and_ties"]),
    ("Do raw row counts exclude cancelled invoices?", ["raw_row_counts"]),
    ("How to compute average distinct products per invoice?", ["two_level_subquery"]),
    ("Average quantity per line item: should I group by invoice_no?", ["line_item_vs_invoice"]),
]


def evaluate():
    rows = []
    hits_at_1 = 0
    hits_at_3 = 0
    reciprocal_rank_sum = 0.0
    for query, expected in QUERIES:
        results = search_definitions(query, top_k=3)
        ids = [item["id"] for item in results]
        rank = None
        for index, item_id in enumerate(ids, start=1):
            if item_id in expected:
                rank = index
                break
        hits_at_1 += int(rank == 1)
        hits_at_3 += int(rank is not None and rank <= 3)
        reciprocal_rank_sum += 0.0 if rank is None else 1.0 / rank
        rows.append(
            {
                "query": query,
                "expected_ids": expected,
                "retrieved_ids": ids,
                "rank": rank,
                "top_score": results[0]["score"] if results else 0.0,
            }
        )
    count = len(QUERIES)
    return {
        "metric": "BM25 retrieval over 12 curated business-definition notes",
        "query_count": count,
        "hit_at_1": round(hits_at_1 / count, 4),
        "hit_at_3": round(hits_at_3 / count, 4),
        "mrr": round(reciprocal_rank_sum / count, 4),
        "queries": rows,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate the knowledge-retrieval layer.")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "reports" / "retrieval-eval.json")
    args = parser.parse_args()
    report = evaluate()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"hit@1={report['hit_at_1']:.1%} hit@3={report['hit_at_3']:.1%} MRR={report['mrr']:.3f} "
        f"({report['query_count']} queries)"
    )
    for row in report["queries"]:
        status = "OK" if row["rank"] else "MISS"
        print(f"  [{status}] rank={row['rank']} {row['query'][:60]} -> {row['retrieved_ids']}")


if __name__ == "__main__":
    main()
