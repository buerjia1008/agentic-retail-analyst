"""Dependency-free knowledge retrieval and deterministic routing layer.

Provides:
1. Original pure-Python BM25Index (`search_definitions`) kept intact for
   apples-to-apples comparison against earlier reports.
2. Hybrid lexical retrieval (`search_definitions_hybrid`) combining:
   - fielded BM25 over title, domain aliases/synonyms, and body text;
   - character n-gram TF-IDF cosine similarity for morphology/typo resilience;
   - Reciprocal Rank Fusion (RRF, k=60).
3. Deterministic query router (`route_definitions`) that injects at most top-k
   relevant business-definition notes only when relevance exceeds a threshold,
   abstaining cleanly on off-topic or trivial queries so small LLMs are not
   distracted by an extra tool call (turning the v8 tool-mode ablation into a
   routed context-injection strategy).
"""
import math
import re
from collections import Counter

DOCUMENTS = [
    {
        "id": "sales_filter",
        "title": "Sales / revenue / units filter",
        "aliases": "valid sales exclude cancelled negative quantity gross turnover units sold net sales filter",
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
        "aliases": "turnover sales amount monetary value line total spend billing gbp price times quantity",
        "text": (
            "Revenue equals quantity multiplied by unit_price (quantity * "
            "unit_price). Round money to two decimals with ROUND(value, 2). "
            "Total revenue is SUM(quantity * unit_price) over the filtered rows."
        ),
    },
    {
        "id": "cancellation",
        "title": "Cancelled invoices",
        "aliases": "refund refunded return credit note C-prefix canceled voided reversal aborted order",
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
        "aliases": "transaction row basket order receipt granularity average unit price average quantity",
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
        "aliases": (
            "aov average order value basket size per order per invoice average spend per basket "
            "nested aggregate subquery having count entities above threshold"
        ),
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
        "aliases": "proportion ratio pct percent contribution fraction breakdown market share denominator",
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
        "aliases": "calendar year month yyyy-mm timestamp extract date range strftime substr 2011 november",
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
        "aliases": "day of week monday tuesday wednesday thursday friday saturday sunday label name digit",
        "text": (
            "strftime('%w', invoice_date) returns '0' to '6' where 0 is Sunday. "
            "When an English weekday name is requested, map it with a CASE "
            "expression to 'Sunday'..'Saturday' and never return the raw number."
        ),
    },
    {
        "id": "customer_nulls",
        "title": "Missing customer_id",
        "aliases": "guest checkout anonymous shopper null customer unrecorded buyer missing id unknown user",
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
        "aliases": "sku item code postage shipping manual discount bank charges fee non-merchandise product",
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
        "aliases": "decimal places round sort order ascending descending tiebreak limit top n formatting",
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
        "aliases": "unfiltered all rows zero price missing description data quality anomalies raw dataset",
        "text": (
            "Questions about raw row counts, cancelled invoices, returns with "
            "negative quantity, missing description, or zero unit_price consider "
            "all rows unless the question specifies a filter. Do not apply the "
            "sales filter (quantity > 0, not cancelled) to these questions."
        ),
    },
]

_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_STOPWORDS = frozenset(
    {
        "a", "an", "the", "is", "are", "was", "were", "be", "to", "of", "in",
        "on", "at", "for", "with", "and", "or", "by", "from", "as", "it",
        "this", "that", "how", "what", "which", "do", "does", "did", "can",
        "should", "i", "my", "me", "we", "you", "there", "have", "has", "had",
        "be", "been", "all", "any", "not", "no", "into", "about", "many",
    }
)


def _tokenize(text, drop_stopwords=False):
    tokens = _TOKEN_RE.findall(text.casefold())
    normalized = []
    for token in tokens:
        if drop_stopwords and token in _STOPWORDS:
            continue
        if len(token) > 4 and token.endswith("ies"):
            token = token[:-3] + "y"
        elif len(token) > 4 and token.endswith("es") and not token.endswith("ses"):
            token = token[:-2]
        elif len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
            token = token[:-1]
        # Light stemming for common retail variants (cancelled/canceling/canceled).
        if len(token) > 6 and token.endswith("ing"):
            token = token[:-3]
        elif len(token) > 5 and token.endswith("ed"):
            token = token[:-2]
        if drop_stopwords and token in _STOPWORDS:
            continue
        normalized.append(token)
    return normalized


def _char_ngrams(text, n_min=3, n_max=4):
    cleaned = re.sub(r"[^a-z0-9]+", " ", text.casefold()).strip()
    grams = []
    for word in cleaned.split():
        padded = f"<{word}>"
        for n in range(n_min, n_max + 1):
            if len(padded) >= n:
                for i in range(len(padded) - n + 1):
                    grams.append(padded[i : i + n])
    return grams


class BM25Index:
    """Original pure-Python BM25 index (title + text)."""

    def __init__(self, documents, k1=1.5, b=0.75, use_aliases=False, drop_stopwords=False):
        self.documents = list(documents)
        self.k1 = k1
        self.b = b
        self.drop_stopwords = drop_stopwords
        self.doc_tokens = []
        for doc in self.documents:
            parts = [doc["title"], doc["title"], doc["text"]] if use_aliases else [doc["title"], doc["text"]]
            if use_aliases and doc.get("aliases"):
                parts.extend([doc["aliases"], doc["aliases"]])
            self.doc_tokens.append(_tokenize(" ".join(parts), drop_stopwords=drop_stopwords))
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
        query_tokens = _tokenize(query, drop_stopwords=self.drop_stopwords)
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


class CharNgramIndex:
    """Lightweight character n-gram TF-IDF cosine retriever (handles typos/variants)."""

    def __init__(self, documents):
        self.documents = list(documents)
        self.doc_counts = [
            Counter(_char_ngrams(" ".join([doc["title"], doc.get("aliases", ""), doc["text"]])))
            for doc in self.documents
        ]
        df = Counter()
        for counts in self.doc_counts:
            df.update(counts.keys())
        n_docs = len(self.documents)
        self.idf = {g: math.log((n_docs + 1) / (freq + 1)) + 1.0 for g, freq in df.items()}
        self.doc_vectors = []
        self.doc_norms = []
        for counts in self.doc_counts:
            vec = {g: (1 + math.log(c)) * self.idf[g] for g, c in counts.items()}
            norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
            self.doc_vectors.append(vec)
            self.doc_norms.append(norm)

    def search(self, query, top_k=3):
        q_counts = Counter(_char_ngrams(query))
        if not q_counts:
            return []
        q_vec = {g: (1 + math.log(c)) * self.idf[g] for g, c in q_counts.items() if g in self.idf}
        if not q_vec:
            return []
        q_norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1.0
        scored = []
        for idx, (d_vec, d_norm) in enumerate(zip(self.doc_vectors, self.doc_norms)):
            dot = sum(val * d_vec.get(g, 0.0) for g, val in q_vec.items())
            if dot > 0:
                sim = dot / (q_norm * d_norm)
                doc = self.documents[idx]
                scored.append(
                    {
                        "id": doc["id"],
                        "title": doc["title"],
                        "score": round(sim, 4),
                        "text": doc["text"],
                    }
                )
        scored.sort(key=lambda item: (-item["score"], item["id"]))
        return scored[:top_k]


def rrf_fuse(rank_lists, k=60, top_k=3):
    """Reciprocal Rank Fusion across multiple ranked result lists."""
    scores = {}
    meta = {}
    channels = {}
    for channel_name, items in rank_lists.items():
        for rank, item in enumerate(items, start=1):
            doc_id = item["id"]
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
            meta[doc_id] = item
            channels.setdefault(doc_id, []).append(channel_name)
    fused = [
        {
            "id": doc_id,
            "title": meta[doc_id]["title"],
            "score": round(score, 6),
            "text": meta[doc_id]["text"],
            "matched_channels": channels[doc_id],
        }
        for doc_id, score in scores.items()
    ]
    fused.sort(key=lambda item: (-item["score"], item["id"]))
    return fused[:top_k]


# High-signal deterministic routing patterns for common SQL failure families.
_ROUTING_PATTERNS = [
    (re.compile(r"\b(average|avg)\b.*\b(invoice|order|basket)\b|\baov\b|\bper\s+invoice\b", re.I), "two_level_subquery"),
    (re.compile(r"\b(how many|count)\b.*\b(above|over|more than|at least)\b", re.I), "two_level_subquery"),
    (re.compile(r"\b(percentage|percent|share|proportion|ratio)\b", re.I), "share_percentage"),
    (re.compile(r"\b(weekday|day of the week|monday|friday|sunday)\b", re.I), "weekday"),
    (re.compile(r"\b(cancel|cancelled|canceled|return|returned|refund|negative quantity)\b", re.I), "cancellation"),
    (re.compile(r"\b(missing|null|guest|anonymous)\b.*\bcustomer", re.I), "customer_nulls"),
    (re.compile(r"\b(average|avg)\b.*\b(line item|unit price|quantity)\b", re.I), "line_item_vs_invoice"),
]

_DOC_BY_ID = {doc["id"]: doc for doc in DOCUMENTS}
_INDEX = BM25Index(DOCUMENTS)
_FIELDED_INDEX = BM25Index(DOCUMENTS, use_aliases=True, drop_stopwords=True)
_NGRAM_INDEX = CharNgramIndex(DOCUMENTS)


def search_definitions(query, top_k=3):
    """Original BM25 search (preserved for baseline comparability)."""
    return _INDEX.search(query, top_k=top_k)


def search_definitions_fielded(query, top_k=3):
    """Fielded BM25 with domain aliases and stopword filtering."""
    return _FIELDED_INDEX.search(query, top_k=top_k)


def search_definitions_hybrid(query, top_k=3, rrf_k=60):
    """Hybrid lexical search fusing fielded BM25 and character n-gram TF-IDF via RRF."""
    bm25_hits = _FIELDED_INDEX.search(query, top_k=max(top_k * 2, 6))
    ngram_hits = _NGRAM_INDEX.search(query, top_k=max(top_k * 2, 6))
    if not bm25_hits and not ngram_hits:
        return []
    return rrf_fuse({"fielded_bm25": bm25_hits, "char_ngram": ngram_hits}, k=rrf_k, top_k=top_k)


def route_definitions(question, top_k=2, min_bm25_score=3.0, min_ngram_score=0.25):
    """Deterministically select up to `top_k` relevant rules for prompt injection.

    Combines high-precision intent patterns with a score-gated hybrid retriever
    so off-topic questions receive zero injected notes (avoiding context noise).
    """
    if not isinstance(question, str) or not question.strip():
        return []

    bm25_hits = _FIELDED_INDEX.search(question, top_k=max(top_k * 2, 6))
    ngram_hits = _NGRAM_INDEX.search(question, top_k=max(top_k * 2, 6))
    top_bm25 = bm25_hits[0]["score"] if bm25_hits else 0.0
    top_ngram = ngram_hits[0]["score"] if ngram_hits else 0.0

    selected = []
    seen = set()
    for pattern, doc_id in _ROUTING_PATTERNS:
        if pattern.search(question) and doc_id not in seen:
            doc = _DOC_BY_ID[doc_id]
            selected.append(
                {
                    "id": doc_id,
                    "title": doc["title"],
                    "score": 1.0,
                    "text": doc["text"],
                    "matched_channels": ["intent_router"],
                }
            )
            seen.add(doc_id)
            if len(selected) >= top_k:
                return selected

    if top_bm25 < min_bm25_score and top_ngram < min_ngram_score:
        return selected

    fused = rrf_fuse({"fielded_bm25": bm25_hits, "char_ngram": ngram_hits}, top_k=top_k + len(seen))
    for item in fused:
        if item["id"] in seen:
            continue
        selected.append(item)
        seen.add(item["id"])
        if len(selected) >= top_k:
            break
    return selected


def format_routed_context(notes):
    """Render routed notes as a compact prompt block with note IDs."""
    if not notes:
        return ""
    lines = ["Relevant business definitions (auto-routed):"]
    for note in notes:
        lines.append(f"- [{note['id']}] {note['text']}")
    return "\n".join(lines)
