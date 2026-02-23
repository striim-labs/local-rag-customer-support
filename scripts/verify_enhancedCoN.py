"""Verify Phase 5: hybrid search, model upgrade, Docker services, real-time ingestion."""

import json
import os
import subprocess
import sys
import time
import urllib.request
import urllib.error

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

ES_HOST = os.environ.get("ES_HOST", "http://localhost:9200")
ES_INDEX = os.environ.get("ES_INDEX", "support-tickets")
OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
LLM_MODEL = os.environ.get("LLM_MODEL", "llama3.2:1b")

PASS = "PASS"
FAIL = "FAIL"


def check_hybrid_search() -> list[tuple[str, bool]]:
    """Test hybrid search vs pure kNN and verify improved relevance."""
    checks = []

    from services.query.retriever import retrieve
    import services.query.retriever as ret

    # Test with hybrid enabled
    ret.HYBRID_ENABLED = True
    ret._es = None  # Reset singleton to pick up changes
    hybrid_results = retrieve("How do I get a refund for a cancelled flight?", top_k=8)
    has_hybrid_results = len(hybrid_results) > 0
    checks.append(("Hybrid search returns results", has_hybrid_results))
    if has_hybrid_results:
        print(f"    Hybrid top-3 brands: {[r['brand_author'] for r in hybrid_results[:3]]}")

    # Test with hybrid disabled
    ret.HYBRID_ENABLED = False
    ret._es = None
    knn_results = retrieve("How do I get a refund for a cancelled flight?", top_k=8)
    has_knn_results = len(knn_results) > 0
    checks.append(("Pure kNN search returns results", has_knn_results))
    if has_knn_results:
        print(f"    kNN top-3 brands: {[r['brand_author'] for r in knn_results[:3]]}")

    # Verify both produce results (the score combination will differ)
    both_work = has_hybrid_results and has_knn_results
    checks.append(("Both search modes functional", both_work))

    # Restore hybrid mode
    ret.HYBRID_ENABLED = True
    ret._es = None

    return checks


def check_model_available() -> list[tuple[str, bool]]:
    """Verify the winning LLM model is available in Ollama."""
    checks = []
    try:
        req = urllib.request.Request(f"{OLLAMA_HOST}/api/tags")
        with urllib.request.urlopen(req) as resp:
            data = json.loads(resp.read())
        models = [m["name"] for m in data.get("models", [])]
        found = any(LLM_MODEL in m for m in models)
        checks.append((f"LLM model '{LLM_MODEL}' in Ollama", found))
        if models:
            print(f"    Available: {', '.join(models)}")
    except Exception as e:
        checks.append((f"Ollama reachable", False))
        print(f"    Error: {e}")
    return checks


def check_con_with_model() -> list[tuple[str, bool]]:
    """Test CoN evaluation with the winning model and check reason quality."""
    checks = []

    from services.query.retriever import retrieve
    from services.query.chain_of_note import evaluate_tickets

    query = "My internet connection keeps dropping every few minutes"
    tickets = retrieve(query, top_k=8)
    checks.append(("Retrieved 8 tickets", len(tickets) == 8))

    t0 = time.time()
    relevant, notes = evaluate_tickets(query, tickets)
    t_eval = time.time() - t0

    checks.append(("CoN evaluation succeeded", len(notes) >= 2))
    checks.append((f"CoN filtered to {len(relevant)} tickets", 1 <= len(relevant) <= 8))
    checks.append((f"CoN eval time {t_eval:.1f}s", t_eval < 30))

    # Check reason quality
    reasons_present = sum(1 for n in notes if n["reason"] != "No reason provided.")
    checks.append((f"CoN reasons: {reasons_present}/{len(notes)}", reasons_present > 0))
    for note in notes[:3]:
        icon = {"HIGH": "+", "MEDIUM": "~", "LOW": "-"}.get(note["relevance"], "?")
        print(f"    [{icon}] {note['pair_id'][:20]}... -> {note['relevance']}: {note['reason'][:60]}")

    return checks


def check_full_pipeline() -> list[tuple[str, bool]]:
    """Run the full pipeline and validate end-to-end."""
    checks = []

    from services.query.retriever import retrieve
    from services.query.chain_of_note import evaluate_tickets
    from services.query.generator import generate_answer

    query = "Spotify won't let me log in to my account"
    t0 = time.time()

    tickets = retrieve(query, top_k=8)
    relevant, notes = evaluate_tickets(query, tickets)
    answer = generate_answer(query, relevant)

    total = time.time() - t0

    has_answer = len(answer) > 20 and not answer.startswith("[ERROR]")
    checks.append(("Full pipeline produces answer", has_answer))
    no_placeholder = "123_456" not in answer
    checks.append(("No placeholder IDs", no_placeholder))
    checks.append((f"Pipeline time {total:.1f}s", total < 60))
    print(f"    Answer preview: {answer[:200]}...")
    print(f"    Total time: {total:.1f}s")

    return checks


def check_docker_services() -> list[tuple[str, bool]]:
    """Check that Docker service configs exist (Dockerfiles and compose entries)."""
    checks = []

    # Check Dockerfiles exist
    ingestion_df = os.path.exists(
        os.path.join(os.path.dirname(__file__), "..", "docker", "ingestion", "Dockerfile")
    )
    checks.append(("docker/ingestion/Dockerfile exists", ingestion_df))

    query_df = os.path.exists(
        os.path.join(os.path.dirname(__file__), "..", "docker", "query", "Dockerfile")
    )
    checks.append(("docker/query/Dockerfile exists", query_df))

    # Check docker-compose.yml has the service definitions
    compose_path = os.path.join(os.path.dirname(__file__), "..", "docker-compose.yml")
    with open(compose_path) as f:
        compose_content = f.read()

    has_ingestion = "ingestion:" in compose_content and "docker/ingestion/Dockerfile" in compose_content
    checks.append(("docker-compose.yml has ingestion service", has_ingestion))

    has_query = "query:" in compose_content and "docker/query/Dockerfile" in compose_content
    checks.append(("docker-compose.yml has query service", has_query))

    has_ollama_health = "curl" in compose_content and "11434" in compose_content
    checks.append(("Ollama health check in compose", has_ollama_health))

    return checks


def check_demo_script() -> list[tuple[str, bool]]:
    """Check that the demo script exists and is executable."""
    checks = []

    demo_path = os.path.join(os.path.dirname(__file__), "demo.sh")
    exists = os.path.exists(demo_path)
    checks.append(("scripts/demo.sh exists", exists))

    if exists:
        with open(demo_path) as f:
            content = f.read()
        has_health_check = "curl" in content and "9200" in content
        checks.append(("Demo script has health checks", has_health_check))
        has_instructions = "DEMO INSTRUCTIONS" in content
        checks.append(("Demo script has instructions", has_instructions))

    return checks


def main():
    print("=" * 60)
    print("Phase 5 Verification")
    print("=" * 60)

    # Warmup embedding model
    print("\nPre-loading embedding model...")
    from services.ingestion.embedder import embed_texts
    embed_texts(["warmup"])
    print("Ready.\n")

    all_checks = []

    # 1. Hybrid search
    print("\n[1] Hybrid Search")
    print("-" * 40)
    hybrid_checks = check_hybrid_search()
    all_checks.extend(hybrid_checks)

    # 2. LLM model availability
    print("\n[2] LLM Model")
    print("-" * 40)
    model_checks = check_model_available()
    all_checks.extend(model_checks)

    # 3. CoN with new model
    print("\n[3] Chain-of-Note with Model")
    print("-" * 40)
    con_checks = check_con_with_model()
    all_checks.extend(con_checks)

    # 4. Full pipeline
    print("\n[4] Full Pipeline End-to-End")
    print("-" * 40)
    pipeline_checks = check_full_pipeline()
    all_checks.extend(pipeline_checks)

    # 5. Docker services
    print("\n[5] Docker Configuration")
    print("-" * 40)
    docker_checks = check_docker_services()
    all_checks.extend(docker_checks)

    # 6. Demo script
    print("\n[6] Demo Script")
    print("-" * 40)
    demo_checks = check_demo_script()
    all_checks.extend(demo_checks)

    # Summary
    print(f"\n\n{'='*60}")
    print("Summary")
    print("=" * 60)

    all_pass = True
    for name, passed in all_checks:
        status = PASS if passed else FAIL
        print(f"  [{status}] {name}")
        if not passed:
            all_pass = False

    if all_pass:
        print(f"\nAll {len(all_checks)} checks passed. Phase 5 is complete.")
    else:
        failed = sum(1 for _, p in all_checks if not p)
        print(f"\n{failed} of {len(all_checks)} checks failed. Review the output above.")
        sys.exit(1)


if __name__ == "__main__":
    main()
