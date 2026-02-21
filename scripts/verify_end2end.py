"""Verify Phase 2: document count, embedding check, test kNN query, Ollama model."""

import json
import os
import sys
import urllib.request
import urllib.error

from elasticsearch import Elasticsearch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from services.ingestion.embedder import embed_texts

ES_HOST = os.environ.get("ES_HOST", "http://localhost:9200")
ES_INDEX = os.environ.get("ES_INDEX", "support-tickets")
OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
LLM_MODEL = os.environ.get("LLM_MODEL", "nchapman/dolphin3.0-qwen2.5:0.5b")

PASS = "PASS"
FAIL = "FAIL"


def check_document_count(es):
    count = es.count(index=ES_INDEX)["count"]
    status = PASS if count == 10_000 else FAIL
    print(f"[{status}] Document count: {count} (expected: 10,000)")
    return count == 10_000


def check_embedding_sample(es):
    result = es.search(index=ES_INDEX, body={"size": 1, "_source": ["pair_id", "embedding", "combined_text"]})
    hit = result["hits"]["hits"][0]["_source"]
    dim = len(hit["embedding"])
    has_combined = bool(hit.get("combined_text"))
    status = PASS if dim == 384 and has_combined else FAIL
    print(f"[{status}] Sample document '{hit['pair_id']}': embedding dims={dim}, has combined_text={has_combined}")
    return dim == 384 and has_combined


def check_knn_search(es):
    query_text = "My internet connection keeps dropping every few minutes"
    query_embedding = embed_texts([query_text])[0]

    result = es.search(
        index=ES_INDEX,
        body={
            "knn": {
                "field": "embedding",
                "query_vector": query_embedding,
                "k": 5,
                "num_candidates": 50,
            },
            "_source": ["pair_id", "customer_text", "brand_text", "brand_author"],
        },
    )

    hits = result["hits"]["hits"]
    status = PASS if len(hits) == 5 else FAIL
    print(f"[{status}] kNN search returned {len(hits)} results (expected: 5)")
    print(f"  Query: \"{query_text}\"")
    for i, hit in enumerate(hits):
        src = hit["_source"]
        score = hit["_score"]
        print(f"  #{i+1} (score={score:.4f}) [{src['brand_author']}]")
        print(f"       Customer: {src['customer_text'][:100]}...")
        print(f"       Brand:    {src['brand_text'][:100]}...")
    return len(hits) == 5


def check_ollama_model():
    try:
        req = urllib.request.Request(f"{OLLAMA_HOST}/api/tags")
        with urllib.request.urlopen(req) as resp:
            data = json.loads(resp.read())
        models = [m["name"] for m in data.get("models", [])]
        found = any(LLM_MODEL in m for m in models)
        status = PASS if found else FAIL
        print(f"[{status}] Ollama model '{LLM_MODEL}' available: {found}")
        if models:
            print(f"  Available models: {', '.join(models)}")
        return found
    except Exception as e:
        print(f"[{FAIL}] Ollama check failed: {e}")
        return False


def main():
    print("=" * 60)
    print("Phase 2 Verification")
    print("=" * 60)

    es = Elasticsearch(ES_HOST)
    info = es.info()
    print(f"Elasticsearch: {info['version']['number']} at {ES_HOST}\n")

    results = []
    results.append(("Document count", check_document_count(es)))
    print()
    results.append(("Embedding sample", check_embedding_sample(es)))
    print()
    results.append(("kNN search", check_knn_search(es)))
    print()
    results.append(("Ollama model", check_ollama_model()))

    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    all_pass = True
    for name, passed in results:
        status = PASS if passed else FAIL
        print(f"  [{status}] {name}")
        if not passed:
            all_pass = False

    if all_pass:
        print("\nAll checks passed. Phase 2 is complete.")
    else:
        print("\nSome checks failed. Review the output above.")
        sys.exit(1)


if __name__ == "__main__":
    main()
