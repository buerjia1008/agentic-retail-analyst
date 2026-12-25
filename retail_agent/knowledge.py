"""Small, dependency-free knowledge-retrieval layer for business definitions.

The retriever is a pure-Python BM25 index over a curated set of short notes
derived from the benchmark conventions and the dataset schema. It is used as an
optional tool (`search_retail_definitions`) so the agent can look up "how is
revenue defined", "how do I compute average invoice value", etc. and cite the
note it used.
"""
import math
import re
from collections import Counter

DOCUMENTS = [
    {
        "id": "sales_filter",
        "title": "Sales / revenue / units filter",
        "text": (
            "Questions about sales, revenue, or units sold exclude cancelled "
            "invoices (invoice_no starting with 'C') and non-positive quantities "
            "(quantity > 0). Apply invoice_no NOT LIKE 'C%' AND quantity > 0. "
            "Do not apply this filter to questions about cancellations, returns, "
            "raw row counts, or missing values unless the question asks for it."
        ),
    },
    {
        "id": "revenue_definition",
        "title": "Revenue definition",
        "text": (
            "Revenue equals quantity multiplied by unit_price (quantity * "
            "unit_price). Round money to two decimals with ROUND(value, 2). "
            "Total revenue is SUM(quantity * unit_price) over the filtered rows."
        ),
    },
    {
        "id": "cancellation",
        "title": "Cancelled invoices",
        "text": (
            "Cancelled invoices are identified by invoice_no starting with 'C' "
            "(invoice_no LIKE 'C%'). They are return or cancellation records with "
            "negative quantities. Count distinct cancelled invoice numbers with "
            "COUNT(DISTINCT invoice_no) WHERE invoice_no LIKE 'C%'."
        ),
    },
    {
        "id": "line_item_vs_invoice",
        "title": "Line item versus invoice",
        "text": (
            "A line item is one row of retail_transactions. An invoice is a group "
            "of rows sharing the same invoice_no. Average per line item means AVG "
            "over the filtered rows: do NOT add GROUP BY invoice_no. Average per "
            "invoice means average of per-invoice totals: first one row per "
            "invoice_no, then aggregate those totals. Average quantity per line "
            "item is simply AVG(quantity) over rows."
        ),
    },
    {
        "id": "two_level_subquery",
        "title": "Two-level subquery pattern",
        "text": (
            "Questions such as average invoice value, average number of distinct "
            "products per invoice, average invoice value by country, and how many "
            "invoices have total value above X require two levels of aggregation. "
            "Write a subquery that groups by invoice_no (SELECT invoice_no, "
            "SUM(quantity * unit_price) AS invoice_total FROM ... WHERE ... GROUP "
            "BY invoice_no HAVING ...), then aggregate the subquery in the outer "
            "query with AVG or COUNT. Never write AVG(COUNT(...)) and never end "
            "with GROUP BY ... HAVING ... when a single count is requested."
        ),
    },
    {
        "id": "share_percentage",
        "title": "Share and percentage",
        "text": (
            "For a share or percentage, the numerator is restricted to the subset "
            "(for example country = 'United Kingdom') while the denominator covers "
            "the whole filtered population: ROUND(100.0 * SUM(CASE WHEN condition "
            "THEN quantity * unit_price ELSE 0 END) / SUM(quantity * unit_price), 2). "
            "Both parts use the same sales filter; only the numerator has the "
            "subset condition."
        ),
    },
    {
        "id": "date_format",
        "title": "Date and month handling",
        "text": (
            "invoice_date is stored as TEXT in the format 'YYYY-MM-DD HH:MM:SS'. "
            "Use strftime('%Y-%m', invoice_date) for YYYY-MM, substr(invoice_date, "
            "1, 4) for a calendar year, and substr(invoice_date, 1, 7) for YYYY-MM. "
            "Filter a year with substr(invoice_date, 1, 4) = '2011'."
        ),
    },
    {
        "id": "weekday",
        "title": "Weekday names",
        "text": (
            "strftime('%w', invoice_date) returns '0' to '6' where 0 is Sunday. "
            "When an English weekday name is requested, map it with a CASE "
            "expression to 'Sunday'..'Saturday' and never return the raw number."
        ),
    },
    {
        "id": "customer_nulls",
        "title": "Missing customer_id",
        "text": (
            "customer_id is TEXT and is NULL for guest checkouts (about a quarter "
            "of rows). Exclude customer_id IS NULL when counting distinct customers "
            "unless the question asks about missing IDs. COUNT(DISTINCT customer_id) "
            "ignores NULL values automatically."
        ),
    },
    {
        "id": "stock_code",
        "title": "Stock codes and products",
        "text": (
            "stock_code identifies a product and is a TEXT column. It also contains "
            "non-product codes such as POST, M, D and BANK CHARGES. Group by "
            "stock_code when asked about products; use COUNT(DISTINCT stock_code) "
            "for distinct products."
        ),
    },
    {
        "id": "rounding_and_ties",
        "title": "Rounding, ordering and tie-breaks",
        "text": (
            "Round money and percentages to two decimals with ROUND(value, 2). "
            "Return exactly the requested columns in the requested order. Follow "
            "ORDER BY direction and tie-breaks stated in the question (for example "
            "ORDER BY revenue DESC, country ASC LIMIT 5)."
        ),
    },
    {
        "id": "raw_row_counts",
        "title": "Raw row counts and edge cases",
        "text": (
            "Questions about raw row counts, cancelled invoices, returns with "
            "negative quantity, missing description, or zero unit_price consider "
            "all rows unless the question specifies a filter. Do not apply the "
            "sales filter (quantity > 0, not cancelled) to these questions."
        ),
    },
]

_TOKEN_RE = re.compile(r"[a-z0-9_]+")


def _tokenize(text):
    tokens = _TOKEN_RE.findall(text.casefold())
    # Light normalization so "cancelled"/"cancellations" and "invoices"/"invoice" meet.
    normalized = []
    for token in tokens:
        if len(token) > 4 and token.endswith("ies"):
            token = token[:-3] + "y"
        elif len(token) > 4 and token.endswith("es") and not token.endswith("ses"):
            token = token[:-2]
        elif len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
            token = token[:-1]
        normalized.append(token)
    return normalized


class BM25Index:
    def __init__(self, documents, k1=1.5, b=0.75):
        self.documents = list(documents)
        self.k1 = k1
        self.b = b
        self.doc_tokens = [(_tokenize(doc["title"] + " " + doc["text"])) for doc in self.documents]
        self.doc_lengths = [len(tokens) for tokens in self.doc_tokens]
        self.average_length = sum(self.doc_lengths) / max(1, len(self.doc_lengths))
        self.term_frequencies = [Counter(tokens) for tokens in self.doc_tokens]
        document_frequency = Counter()
        for frequencies in self.term_frequencies:
            document_frequency.update(frequencies.keys())
        total_documents = len(self.documents)
        self.idf = {
            term: math.log(1 + (total_documents - frequency + 0.5) / (frequency + 0.5))
            for term, frequency in document_frequency.items()
        }

    def search(self, query, top_k=3):
        query_tokens = _tokenize(query)
        if not query_tokens:
            return []
        scored = []
        for index, frequencies in enumerate(self.term_frequencies):
            score = 0.0
            length = self.doc_lengths[index]
            for token in set(query_tokens):
                frequency = frequencies.get(token, 0)
                if not frequency:
                    continue
                denominator = frequency + self.k1 * (
                    1 - self.b + self.b * length / self.average_length
                )
                score += self.idf.get(token, 0.0) * frequency * (self.k1 + 1) / denominator
            if score > 0:
                document = self.documents[index]
                scored.append(
                    {
                        "id": document["id"],
                        "title": document["title"],
                        "score": round(score, 4),
                        "text": document["text"],
                    }
                )
        scored.sort(key=lambda item: (-item["score"], item["id"]))
        return scored[:top_k]


_INDEX = BM25Index(DOCUMENTS)


def search_definitions(query, top_k=3):
    return _INDEX.search(query, top_k=top_k)
