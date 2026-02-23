"""Evaluate multiple LLM models against the standard verification queries.

Measures CoN reason quality, citation accuracy, synthesis depth, and latency
for each candidate model against the same three queries used in Phase 4.
"""

import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from services.query.retriever import retrieve
from services.query.chain_of_note import evaluate_tickets
from services.query.generator import generate_answer
import services.query.ollama_client as oc

QUERIES = [
    "My internet connection keeps dropping every few minutes",
    "How do I get a refund for a cancelled flight?",
    "Spotify won't let me log in to my account",
]

MODELS = [
    "nchapman/dolphin3.0-qwen2.5:0.5b",
    "llama3.2:1b",
    "llama3.2:3b",
    "phi3:mini",
]


def check_model_available(model_name: str) -> bool:
    """Check if a model is available in Ollama."""
    import urllib.request
    import json

    ollama_host = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
    try:
        req = urllib.request.Request(f"{ollama_host}/api/tags")
        with urllib.request.urlopen(req) as resp:
            data = json.loads(resp.read())
        models = [m["name"] for m in data.get("models", [])]
        return any(model_name in m for m in models)
    except Exception:
        return False


def eval_model(model_name: str, cached_tickets: dict) -> dict:
    """Run all queries against a single model, measuring quality and latency."""
    # Override the model for this evaluation run
    oc.LLM_MODEL = model_name
    oc.GENERATE_URL = f"{oc.OLLAMA_HOST}/api/generate"

    print(f"\n{'='*70}")
    print(f"Model: {model_name}")
    print(f"{'='*70}")

    model_results = []

    for query in QUERIES:
        print(f"\n  Query: \"{query}\"")
        print(f"  {'-'*50}")

        tickets = cached_tickets[query]

        # CoN evaluation
        t0 = time.time()
        relevant, notes = evaluate_tickets(query, tickets)
        t_con = time.time() - t0

        # Check CoN reason quality
        reasons_present = sum(1 for n in notes if n["reason"] != "No reason provided.")
        print(f"  CoN: {len(relevant)}/{len(tickets)} HIGH in {t_con:.1f}s | "
              f"Reasons: {reasons_present}/{len(notes)}")

        for note in notes:
            icon = {"HIGH": "+", "MEDIUM": "~", "LOW": "-"}.get(note["relevance"], "?")
            reason_preview = note["reason"][:60] if note["reason"] != "No reason provided." else "(no reason)"
            print(f"    [{icon}] {note['pair_id'][:20]}... -> {note['relevance']}: {reason_preview}")

        # Generate answer
        t0 = time.time()
        answer = generate_answer(query, relevant)
        t_gen = time.time() - t0

        # Check citation quality
        has_real_ids = any(doc["pair_id"] in answer for doc in relevant)
        has_placeholder = "123_456" in answer
        print(f"  Gen: {t_gen:.1f}s | Real IDs: {has_real_ids} | Placeholder: {has_placeholder}")
        print(f"  Answer preview: {answer[:250]}...")
        print(f"  Total: {t_con + t_gen:.1f}s")

        model_results.append({
            "query": query[:40],
            "con_time": t_con,
            "gen_time": t_gen,
            "total_time": t_con + t_gen,
            "tickets_passed": len(relevant),
            "reasons_present": reasons_present,
            "total_notes": len(notes),
            "has_real_ids": has_real_ids,
            "has_placeholder": has_placeholder,
            "answer_len": len(answer),
        })

    return {
        "model": model_name,
        "results": model_results,
    }


def print_comparison_table(all_model_results: list[dict]):
    """Print a summary comparison table across all models."""
    print(f"\n\n{'='*70}")
    print("COMPARISON SUMMARY")
    print(f"{'='*70}")

    header = f"{'Model':<40} {'Avg CoN':>8} {'Avg Gen':>8} {'Avg Tot':>8} {'Reasons':>8} {'RealIDs':>8}"
    print(f"\n{header}")
    print("-" * len(header))

    for mr in all_model_results:
        results = mr["results"]
        avg_con = sum(r["con_time"] for r in results) / len(results)
        avg_gen = sum(r["gen_time"] for r in results) / len(results)
        avg_total = sum(r["total_time"] for r in results) / len(results)
        total_reasons = sum(r["reasons_present"] for r in results)
        total_notes = sum(r["total_notes"] for r in results)
        real_id_count = sum(1 for r in results if r["has_real_ids"])

        print(f"{mr['model']:<40} {avg_con:>7.1f}s {avg_gen:>7.1f}s {avg_total:>7.1f}s "
              f"{total_reasons:>3}/{total_notes:<4} {real_id_count:>3}/{len(results)}")

    print(f"\nLegend: Reasons = CoN notes with explanations / total notes")
    print(f"        RealIDs = queries where answer cited actual ticket IDs / total queries")


def main():
    print("=" * 70)
    print("Phase 5: Model Evaluation")
    print("=" * 70)

    # Warmup embedding model
    print("Pre-loading embedding model...")
    from services.ingestion.embedder import embed_texts
    embed_texts(["warmup"])
    print("Ready.\n")

    # Pre-retrieve tickets (shared across all models, retrieval is model-independent)
    print("Pre-retrieving tickets for all queries...")
    cached_tickets = {}
    for query in QUERIES:
        cached_tickets[query] = retrieve(query, top_k=8)
        print(f"  '{query[:40]}...' -> {len(cached_tickets[query])} tickets")
    print()

    # Check which models are available
    available_models = []
    for model in MODELS:
        if check_model_available(model):
            available_models.append(model)
            print(f"  [OK] {model}")
        else:
            print(f"  [SKIP] {model} — not found in Ollama")

    if not available_models:
        print("\nNo models available. Run: bash scripts/pull_models.sh")
        sys.exit(1)

    # Evaluate each available model
    all_model_results = []
    for model in available_models:
        result = eval_model(model, cached_tickets)
        all_model_results.append(result)

    # Print comparison
    print_comparison_table(all_model_results)

    print("\nModel evaluation complete.")
    print("Select the winning model and update LLM_MODEL in .env.example.")


if __name__ == "__main__":
    main()
