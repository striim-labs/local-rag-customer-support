"""Retrieve semantically similar tickets from Elasticsearch via hybrid kNN + BM25 search."""

import os
import sys

from elasticsearch import Elasticsearch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from services.ingestion.embedder import embed_texts

ES_HOST = os.environ.get("ES_HOST", "http://localhost:9200")
ES_INDEX = os.environ.get("ES_INDEX", "support-tickets")
HYBRID_ENABLED = os.environ.get("HYBRID_ENABLED", "true").lower() == "true"

_es: Elasticsearch | None = None


def get_es() -> Elasticsearch:
    """Lazy singleton Elasticsearch client."""
    global _es
    if _es is None:
        _es = Elasticsearch(ES_HOST)
    return _es


def retrieve(query_text: str, top_k: int = 8) -> list[dict]:
    """Embed a query and return the top-k most similar tickets from ES.

    When HYBRID_ENABLED is true, combines kNN vector search with BM25
    full-text search for improved precision on keyword-specific queries.
    """
    query_embedding = embed_texts([query_text])[0]

    es = get_es()

    body = {
        "knn": {
            "field": "embedding",
            "query_vector": query_embedding,
            "k": top_k,
            "num_candidates": top_k * 10,
        },
        "_source": [
            "pair_id", "customer_text", "brand_text",
            "brand_author", "created_at",
        ],
    }

    if HYBRID_ENABLED:
        body["query"] = {
            "multi_match": {
                "query": query_text,
                "fields": ["customer_text", "brand_text", "combined_text"],
                "type": "best_fields",
                "boost": 0.3,
            }
        }
        body["size"] = top_k

    result = es.search(index=ES_INDEX, body=body)

    hits = []
    for hit in result["hits"]["hits"]:
        doc = hit["_source"]
        doc["score"] = hit["_score"]
        hits.append(doc)

    return hits
