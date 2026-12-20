from rank_bm25 import BM25Okapi
from ragpipeline import retrieve

def naive_rag(question):
    return [r.payload for r in retrieve(question, 5)]


def layout_rag(question, chunks):
    keywords = ["table", "total", "amount", "price", "revenue",
                "quantity", "year", "percentage", "value"]

    is_table_query = any(k in question.lower() for k in keywords)
    candidates = [
        c for c in chunks
        if ("[TABLE]" in c["text"] or "|" in c["text"]) == is_table_query
    ]

    if not candidates:
        candidates = chunks

    bm25 = BM25Okapi([c["text"].lower().split() for c in candidates])
    scores = bm25.get_scores(question.lower().split())

    return [c for c, _ in sorted(
        zip(candidates, scores), key=lambda x: x[1], reverse=True
    )[:5]]


def hybrid_rag(question, chunks, limit=5):
    dense = [r.payload for r in retrieve(question, limit * 2)]

    bm25 = BM25Okapi([c["text"].lower().split() for c in chunks])
    scores = bm25.get_scores(question.lower().split())
    keyword = [c for c, _ in sorted(
        zip(chunks, scores), key=lambda x: x[1], reverse=True
    )[:limit * 2]]

    combined = {}

    for source in [dense, keyword]:
        for rank, item in enumerate(source):
            key = item["text"]
            combined[key] = combined.get(key, 0) + 1 / (60 + rank + 1)

    lookup = {c["text"]: c for c in chunks}

    return [lookup[k] for k in sorted(
        combined, key=combined.get, reverse=True
    )[:limit]]
