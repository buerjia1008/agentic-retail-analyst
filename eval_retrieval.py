"""Retrieval and router benchmark for the business-definition knowledge layer.

Reports apples-to-apples scores on:
1. LEGACY_QUERIES (original 15 queries)
2. HARD_IN_DOMAIN_QUERIES (24 paraphrased, synonym-heavy, or typo queries)
3. OFF_TOPIC_QUERIES (6 unrelated queries testing router abstention)

Compares pure BM25 baseline vs fielded BM25 vs hybrid RRF (fielded BM25 +
character n-gram TF-IDF), and measures prompt-context overhead of routed
injection versus tool mode.
"""
import argparse
import json
from pathlib import Path

from retail_agent.knowledge import (
    format_routed_context,
    route_definitions,
    search_definitions,
    search_definitions_fielded,
    search_definitions_hybrid,
)

PROJECT_ROOT = Path(__file__).resolve().parent

LEGACY_QUERIES = [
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

HARD_IN_DOMAIN_QUERIES = [
    ("What is the average order value (AOV) per basket?", ["two_level_subquery"]),
    ("Which rows represent refunded orders or credit notes?", ["cancellation"]),
    ("How do I compute average spend per receipt?", ["two_level_subquery"]),
    ("How should anonymous guest checkout shoppers be treated?", ["customer_nulls"]),
    ("What proportion of total turnover comes from Germany?", ["share_percentage"]),
    ("Show Monday or Thursday label instead of a digit", ["weekday"]),
    ("What are postage, manual discount, and bank charge SKUs?", ["stock_code"]),
    ("Keep zero price and missing description rows unfiltered", ["raw_row_counts"]),
    ("How do I calculate monetary gross billing for each line?", ["revenue_definition"]),
    ("What decimal places and tiebreak rules apply to rankings?", ["rounding_and_ties"]),
    ("Extract calendar year 2011 and YYYY-MM string", ["date_format"]),
    ("Should I include canceled voided reversals in gross units sold?", ["sales_filter", "cancellation"]),
    ("Count buyers with more than 10 orders", ["two_level_subquery"]),
    ("Average item price across transaction rows", ["line_item_vs_invoice"]),
    ("Handle unknown unrecorded buyer IDs", ["customer_nulls"]),
    ("Market share pct denominator population", ["share_percentage"]),
    ("Non-merchandise fee codes mixed inside product column", ["stock_code"]),
    ("Find voided C-prefix credit receipts", ["cancellation"]),
    ("Sort descending with ascending alphabetical tiebreak", ["rounding_and_ties"]),
    ("Typo: avg invocie basket value", ["two_level_subquery"]),
    ("Typo: cancelld credit reversl invoices", ["cancellation"]),
    ("Typo: percentge market shre breakdown", ["share_percentage"]),
    ("Typo: anonymus custmer checkout", ["customer_nulls"]),
    ("Typo: weekdy name thursdy", ["weekday"]),
]

OFF_TOPIC_QUERIES = [
    "What is the weather in London tomorrow?",
    "Reset my WiFi password please",
    "How do I bake a chocolate cake?",
    "Who won the 2022 World Cup final?",
    "Debug my React useEffect hook",
    "Translate good morning into Japanese",
]


def _score_queries(queries, retriever):
    rows = []
    hits_1 = 0
    hits_3 = 0
    rr_sum = 0.0
    for query, expected in queries:
        results = retriever(query, top_k=3)
        ids = [item["id"] for item in results]
        rank = next((i for i, doc_id in enumerate(ids, start=1) if doc_id in expected), None)
        hits_1 += int(rank == 1)
        hits_3 += int(rank is not None and rank <= 3)
        rr_sum += 0.0 if rank is None else 1.0 / rank
        rows.append(
            {
                "query": query,
                "expected_ids": expected,
                "retrieved_ids": ids,
                "rank": rank,
                "top_score": results[0]["score"] if results else 0.0,
            }
        )
    n = len(queries)
    return {
        "query_count": n,
        "hit_at_1": round(hits_1 / n, 4),
        "hit_at_3": round(hits_3 / n, 4),
        "mrr": round(rr_sum / n, 4),
        "queries": rows,
    }


def _evaluate_router():
    in_domain_hits = 0
    in_domain_chars = []
    for query, expected in LEGACY_QUERIES + HARD_IN_DOMAIN_QUERIES:
        notes = route_definitions(query, top_k=2)
        ids = {n["id"] for n in notes}
        if ids & set(expected):
            in_domain_hits += 1
        in_domain_chars.append(len(format_routed_context(notes)))

    off_topic_triggered = 0
    for query in OFF_TOPIC_QUERIES:
        notes = route_definitions(query, top_k=2)
        if notes:
            off_topic_triggered += 1

    total_in = len(LEGACY_QUERIES) + len(HARD_IN_DOMAIN_QUERIES)
    return {
        "in_domain_queries": total_in,
        "in_domain_hit_at_2": round(in_domain_hits / total_in, 4),
        "mean_injected_chars": round(sum(in_domain_chars) / max(1, len(in_domain_chars)), 1),
        "off_topic_queries": len(OFF_TOPIC_QUERIES),
        "off_topic_false_positives": off_topic_triggered,
        "off_topic_abstention_rate": round(1 - off_topic_triggered / len(OFF_TOPIC_QUERIES), 4),
    }


def evaluate():
    methods = {
        "bm25_baseline": search_definitions,
        "fielded_bm25": search_definitions_fielded,
        "hybrid_rrf": search_definitions_hybrid,
    }
    return {
        "metric": "Retrieval comparison: legacy 15 + hard paraphrased/typo 24 + off-topic abstention 6",
        "legacy_15": {name: _score_queries(LEGACY_QUERIES, fn) for name, fn in methods.items()},
        "hard_24": {name: _score_queries(HARD_IN_DOMAIN_QUERIES, fn) for name, fn in methods.items()},
        "router_eval": _evaluate_router(),
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate the knowledge-retrieval and router layer.")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "reports" / "retrieval-eval-v2.json")
    args = parser.parse_args()
    report = evaluate()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for split in ("legacy_15", "hard_24"):
        print(f"=== {split} ===")
        for name, stats in report[split].items():
            print(f"  {name:14s}: hit@1={stats['hit_at_1']:.1%} hit@3={stats['hit_at_3']:.1%} MRR={stats['mrr']:.3f}")
    r = report["router_eval"]
    print(
        f"=== router ===\n"
        f"  in_domain hit@2={r['in_domain_hit_at_2']:.1%} | "
        f"mean_injected_chars={r['mean_injected_chars']} | "
        f"off_topic abstention={r['off_topic_abstention_rate']:.1%} "
        f"({r['off_topic_queries'] - r['off_topic_false_positives']}/{r['off_topic_queries']})"
    )
    print(f"Report: {args.output}")


if __name__ == "__main__":
    main()
