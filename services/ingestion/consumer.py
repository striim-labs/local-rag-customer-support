"""Kafka consumer that embeds and indexes conversation pairs into Elasticsearch."""

import json
import os
import signal
import sys
from datetime import datetime, timezone

from confluent_kafka import Consumer, KafkaException
from elasticsearch import Elasticsearch, helpers

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from services.ingestion.embedder import embed_texts

KAFKA_BOOTSTRAP = os.environ.get("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
KAFKA_TOPIC = os.environ.get("KAFKA_TOPIC", "support-tickets")
KAFKA_GROUP_ID = os.environ.get("KAFKA_GROUP_ID", "ingestion-service")
ES_HOST = os.environ.get("ES_HOST", "http://localhost:9200")
ES_INDEX = os.environ.get("ES_INDEX", "support-tickets")
BATCH_SIZE = int(os.environ.get("CONSUMER_BATCH_SIZE", "50"))
BATCH_TIMEOUT_S = float(os.environ.get("CONSUMER_BATCH_TIMEOUT", "5.0"))

running = True


def shutdown_handler(signum, frame):
    global running
    print("\nShutting down consumer...")
    running = False


def build_combined_text(customer_text: str, brand_text: str) -> str:
    """Concatenate customer and brand text into a single string for embedding."""
    return f"Customer: {customer_text}\nSupport: {brand_text}"


def index_batch(es: Elasticsearch, batch: list[dict]) -> int:
    """Embed a batch of messages and bulk-index into Elasticsearch."""
    combined_texts = [
        build_combined_text(msg["customer_text"], msg["brand_text"])
        for msg in batch
    ]

    embeddings = embed_texts(combined_texts)

    now = datetime.now(timezone.utc).isoformat()
    actions = []
    for msg, combined, embedding in zip(batch, combined_texts, embeddings):
        actions.append({
            "_index": ES_INDEX,
            "_id": msg["pair_id"],
            "_source": {
                "pair_id": msg["pair_id"],
                "customer_text": msg["customer_text"],
                "brand_text": msg["brand_text"],
                "brand_author": msg["brand_author"],
                "created_at": msg["created_at"],
                "combined_text": combined,
                "embedding": embedding,
                "indexed_at": now,
            },
        })

    success, errors = helpers.bulk(es, actions, raise_on_error=False)
    if errors:
        print(f"  WARNING: {len(errors)} indexing errors in batch")
        for err in errors[:3]:
            print(f"    {err}")
    return success


def main():
    signal.signal(signal.SIGINT, shutdown_handler)
    signal.signal(signal.SIGTERM, shutdown_handler)

    es = Elasticsearch(ES_HOST)
    info = es.info()
    print(f"Connected to Elasticsearch {info['version']['number']} at {ES_HOST}")

    consumer = Consumer({
        "bootstrap.servers": KAFKA_BOOTSTRAP,
        "group.id": KAFKA_GROUP_ID,
        "auto.offset.reset": "earliest",
        "enable.auto.commit": True,
        "auto.commit.interval.ms": 5000,
    })
    consumer.subscribe([KAFKA_TOPIC])
    print(f"Subscribed to Kafka topic '{KAFKA_TOPIC}' (group: {KAFKA_GROUP_ID})")

    print("Pre-loading embedding model...")
    embed_texts(["warmup"])
    print("Ready. Waiting for messages...\n")

    total_indexed = 0
    batch = []

    try:
        while running:
            msg = consumer.poll(timeout=BATCH_TIMEOUT_S)

            if msg is None:
                if batch:
                    count = index_batch(es, batch)
                    total_indexed += count
                    print(f"  Indexed {count} docs (timeout flush). Total: {total_indexed}")
                    batch = []
                continue

            if msg.error():
                raise KafkaException(msg.error())

            try:
                data = json.loads(msg.value().decode("utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError) as e:
                print(f"  Skipping malformed message: {e}")
                continue

            batch.append(data)

            if len(batch) >= BATCH_SIZE:
                count = index_batch(es, batch)
                total_indexed += count
                print(f"  Indexed {count} docs (batch full). Total: {total_indexed}")
                batch = []

    finally:
        if batch:
            count = index_batch(es, batch)
            total_indexed += count
            print(f"  Indexed {count} docs (final flush). Total: {total_indexed}")

        consumer.close()
        print(f"\nConsumer stopped. Total documents indexed: {total_indexed}")


if __name__ == "__main__":
    main()
