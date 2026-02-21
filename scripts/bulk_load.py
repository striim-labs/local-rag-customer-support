"""Bulk-load conversation pairs from CSV directly into Elasticsearch (bypasses Kafka)."""

import csv
import os
import sys
import time
import argparse
from datetime import datetime, timezone

from elasticsearch import Elasticsearch, helpers

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from services.ingestion.embedder import embed_texts
from services.ingestion.consumer import build_combined_text

CSV_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "processed", "conversations.csv")
ES_HOST = os.environ.get("ES_HOST", "http://localhost:9200")
ES_INDEX = os.environ.get("ES_INDEX", "support-tickets")
EMBED_BATCH_SIZE = 256
ES_BULK_CHUNK = 500


def main():
    parser = argparse.ArgumentParser(description="Bulk-load conversations into Elasticsearch")
    parser.add_argument("--limit", type=int, default=None,
                        help="Maximum number of rows to load (default: all)")
    parser.add_argument("--reset-index", action="store_true",
                        help="Delete and recreate the index before loading")
    args = parser.parse_args()

    es = Elasticsearch(ES_HOST)
    info = es.info()
    print(f"Connected to Elasticsearch {info['version']['number']} at {ES_HOST}")

    if args.reset_index:
        print("Resetting index...")
        os.system(f"uv run python {os.path.join(os.path.dirname(__file__), 'setup_es_index.py')}")

    try:
        count = es.count(index=ES_INDEX)["count"]
        print(f"Current document count in '{ES_INDEX}': {count}")
    except Exception:
        print(f"Index '{ES_INDEX}' does not exist. Run scripts/setup_es_index.py first.")
        sys.exit(1)

    with open(CSV_PATH, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    if args.limit:
        rows = rows[:args.limit]

    total = len(rows)
    print(f"\nBulk-loading {total} conversation pairs...")
    print(f"  Embedding batch size: {EMBED_BATCH_SIZE}")
    print(f"  ES bulk chunk size: {ES_BULK_CHUNK}\n")

    start_time = time.time()

    all_actions = []
    for batch_start in range(0, total, EMBED_BATCH_SIZE):
        batch_rows = rows[batch_start:batch_start + EMBED_BATCH_SIZE]

        combined_texts = [
            build_combined_text(row["customer_text"], row["brand_text"])
            for row in batch_rows
        ]

        embeddings = embed_texts(combined_texts, batch_size=EMBED_BATCH_SIZE)

        now = datetime.now(timezone.utc).isoformat()
        for row, combined, embedding in zip(batch_rows, combined_texts, embeddings):
            all_actions.append({
                "_index": ES_INDEX,
                "_id": row["pair_id"],
                "_source": {
                    "pair_id": row["pair_id"],
                    "customer_text": row["customer_text"],
                    "brand_text": row["brand_text"],
                    "brand_author": row["brand_author"],
                    "created_at": row["created_at"],
                    "combined_text": combined,
                    "embedding": embedding,
                    "indexed_at": now,
                },
            })

        print(f"  Embedded {min(batch_start + EMBED_BATCH_SIZE, total)}/{total}")

    print(f"\nIndexing {len(all_actions)} documents into Elasticsearch...")
    success, errors = helpers.bulk(es, all_actions, chunk_size=ES_BULK_CHUNK, raise_on_error=False)

    elapsed = time.time() - start_time

    print(f"\nBulk load complete.")
    print(f"  Successful: {success}")
    if errors:
        print(f"  Errors: {len(errors)}")
        for err in errors[:5]:
            print(f"    {err}")
    print(f"  Time elapsed: {elapsed:.1f}s ({total / elapsed:.0f} docs/sec)")

    es.indices.refresh(index=ES_INDEX)

    count = es.count(index=ES_INDEX)["count"]
    print(f"  Final document count: {count}")


if __name__ == "__main__":
    main()
