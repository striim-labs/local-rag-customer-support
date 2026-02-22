"""Verify Phase 3: end-to-end RAG pipeline (retrieve, generate)."""

import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from services.query.retriever import retrieve
from services.query.generator import generate_answer

QUERIES = [
    "My internet connection keeps dropping every few minutes",
    "How do I get a refund for a cancelled flight?",
    "Spotify won't let me log in to my account",
]


def test_query(query: str) -> bool:
    print(f"\nQuery: \"{query}\"")
    print("-" * 60)

    # Step 1: Retrieve
    t0 = time.time()
    tickets = retrieve(query, top_k=5)
    t_retrieve = time.time() - t0
    print(f"\n[Retrieve] {len(tickets)} tickets in {t_retrieve:.1f}s")
    for i, doc in enumerate(tickets):
        print(f"  #{i+1} (score={doc['score']:.4f}) [{doc['brand_author']}]")
        print(f"       Customer: {doc['customer_text'][:100]}...")
        print(f"       Brand:    {doc['brand_text'][:100]}...")

    # Step 2: Generate answer
    t0 = time.time()
    answer = generate_answer(query, tickets)
    t_gen = time.time() - t0
    print(f"\n[Answer] Generated in {t_gen:.1f}s:")
    print(f"  {answer}")

    total = t_retrieve + t_gen
    print(f"\n  Total pipeline time: {total:.1f}s")

    # Basic checks
    has_tickets = len(tickets) > 0
    has_answer = len(answer) > 20 and not answer.startswith("[ERROR]")
    passed = has_tickets and has_answer

    status = "PASS" if passed else "FAIL"
    print(f"  [{status}] tickets={len(tickets)} answer_len={len(answer)}")
    return passed


def main():
    print("=" * 60)
    print("Phase 3 Verification: End-to-End RAG Pipeline")
    print("=" * 60)

    # Warmup embedding model
    print("Pre-loading embedding model...")
    from services.ingestion.embedder import embed_texts
    embed_texts(["warmup"])
    print("Ready.\n")

    results = []
    for query in QUERIES:
        passed = test_query(query)
        results.append((query[:40], passed))
        print()

    print("=" * 60)
    print("Summary")
    print("=" * 60)
    all_pass = True
    for name, passed in results:
        status = "PASS" if passed else "FAIL"
        print(f"  [{status}] {name}...")
        if not passed:
            all_pass = False

    if all_pass:
        print("\nAll checks passed. Phase 3 is complete.")
    else:
        print("\nSome checks failed. Review the output above.")
        sys.exit(1)


if __name__ == "__main__":
    main()
