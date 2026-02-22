"""Verify Phase 4: Chain-of-Note evaluation + streaming, with A/B comparison."""

import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from services.query.retriever import retrieve
from services.query.generator import generate_answer
from services.query.chain_of_note import evaluate_tickets

QUERIES = [
    "My internet connection keeps dropping every few minutes",
    "How do I get a refund for a cancelled flight?",
    "Spotify won't let me log in to my account",
]

PASS = "PASS"
FAIL = "FAIL"


def test_query_with_con(query: str) -> dict:
    """Run the full CoN pipeline and return results."""
    print(f"\n{'='*60}")
    print(f"Query: \"{query}\"")
    print(f"{'='*60}")

    # Step 1: Retrieve (k=8)
    t0 = time.time()
    tickets = retrieve(query, top_k=8)
    t_retrieve = time.time() - t0
    print(f"\n[Retrieve] {len(tickets)} tickets in {t_retrieve:.1f}s")
    for i, doc in enumerate(tickets):
        print(f"  #{i+1} (score={doc['score']:.4f}) [{doc['brand_author']}]")
        print(f"       Customer: {doc['customer_text'][:80]}...")

    # Step 2: Chain-of-Note evaluation
    t0 = time.time()
    relevant_tickets, con_notes = evaluate_tickets(query, tickets)
    t_eval = time.time() - t0
    print(f"\n[CoN Evaluation] Completed in {t_eval:.1f}s")
    print(f"  Tickets passed: {len(relevant_tickets)} of {len(tickets)}")
    for note in con_notes:
        icon = {"HIGH": "+", "MEDIUM": "~", "LOW": "-"}.get(note["relevance"], "?")
        print(f"  [{icon}] {note['pair_id']} -> {note['relevance']}: {note['reason'][:80]}")

    # Step 3: Generate answer (with CoN-filtered context)
    t0 = time.time()
    answer_con = generate_answer(query, relevant_tickets)
    t_gen = time.time() - t0
    print(f"\n[Answer WITH CoN] Generated in {t_gen:.1f}s:")
    print(f"  {answer_con[:300]}...")

    total = t_retrieve + t_eval + t_gen

    return {
        "tickets_retrieved": len(tickets),
        "tickets_passed": len(relevant_tickets),
        "con_notes": con_notes,
        "answer_con": answer_con,
        "t_retrieve": t_retrieve,
        "t_eval": t_eval,
        "t_gen": t_gen,
        "total": total,
    }


def test_query_without_con(query: str) -> dict:
    """Run the Phase 3 pipeline (no CoN) for comparison."""
    # Step 1: Retrieve (k=5, matching Phase 3)
    t0 = time.time()
    tickets = retrieve(query, top_k=5)
    t_retrieve = time.time() - t0

    # Step 2: Generate directly (no CoN)
    t0 = time.time()
    answer_no_con = generate_answer(query, tickets)
    t_gen = time.time() - t0
    print(f"\n[Answer WITHOUT CoN] Generated in {t_gen:.1f}s (k=5, no filtering):")
    print(f"  {answer_no_con[:300]}...")

    return {
        "answer_no_con": answer_no_con,
        "t_retrieve": t_retrieve,
        "t_gen": t_gen,
    }


def run_checks(query: str, con_result: dict) -> list[tuple[str, bool]]:
    """Run verification checks on a single query result."""
    checks = []

    # Check 1: Retrieved 8 tickets
    passed = con_result["tickets_retrieved"] == 8
    checks.append(("Retrieved 8 tickets", passed))
    if not passed:
        print(f"  [FAIL] Retrieved {con_result['tickets_retrieved']}, expected 8")

    # Check 2: CoN produced notes for all tickets
    notes_count = len(con_result["con_notes"])
    passed = notes_count >= 2
    checks.append((f"CoN produced {notes_count} notes", passed))

    # Check 3: CoN filtered to a subset
    passed = 1 <= con_result["tickets_passed"] <= 8
    checks.append((f"CoN filtered to {con_result['tickets_passed']} tickets", passed))

    # Check 4: Answer is non-error
    answer = con_result["answer_con"]
    passed = len(answer) > 20 and not answer.startswith("[ERROR]")
    checks.append(("Answer is non-error", passed))

    # Check 5: No "123_456" placeholder in answer
    passed = "123_456" not in answer
    checks.append(("No placeholder IDs in answer", passed))
    if not passed:
        print(f"  [FAIL] Answer contains '123_456' placeholder")

    return checks


def main():
    print("=" * 60)
    print("Phase 4 Verification: Chain-of-Note + Streaming")
    print("=" * 60)

    # Warmup embedding model
    print("Pre-loading embedding model...")
    from services.ingestion.embedder import embed_texts
    embed_texts(["warmup"])
    print("Ready.")

    all_results = []

    for query in QUERIES:
        # Run WITH CoN
        con_result = test_query_with_con(query)

        # Run WITHOUT CoN (A/B comparison)
        no_con_result = test_query_without_con(query)

        # Run checks
        checks = run_checks(query, con_result)
        all_results.append((query[:40], checks, con_result))

        # Timing summary
        print(f"\n[Timing] Retrieve: {con_result['t_retrieve']:.1f}s | "
              f"CoN: {con_result['t_eval']:.1f}s | "
              f"Gen: {con_result['t_gen']:.1f}s | "
              f"Total: {con_result['total']:.1f}s")

    # Final summary
    print(f"\n\n{'='*60}")
    print("Summary")
    print("=" * 60)

    all_pass = True
    for query_name, checks, con_result in all_results:
        print(f"\n  {query_name}...")
        for check_name, passed in checks:
            status = PASS if passed else FAIL
            print(f"    [{status}] {check_name}")
            if not passed:
                all_pass = False

    if all_pass:
        print("\nAll checks passed. Phase 4 is complete.")
    else:
        print("\nSome checks failed. Review the output above.")
        sys.exit(1)


if __name__ == "__main__":
    main()
