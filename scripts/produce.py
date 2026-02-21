"""Produce conversation pairs from CSV to the Kafka support-tickets topic."""

import csv
import json
import os
import time
import argparse

from confluent_kafka import Producer

CSV_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "processed", "conversations.csv")
KAFKA_BOOTSTRAP = os.environ.get("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
KAFKA_TOPIC = os.environ.get("KAFKA_TOPIC", "support-tickets")


def delivery_report(err, msg):
    if err is not None:
        print(f"  FAILED: {err}")


def main():
    parser = argparse.ArgumentParser(description="Produce conversation pairs to Kafka")
    parser.add_argument("--mode", choices=["bulk", "stream"], default="bulk",
                        help="bulk: send all rows fast. stream: send in batches with delay.")
    parser.add_argument("--batch-size", type=int, default=10,
                        help="Number of messages per batch in stream mode (default: 10)")
    parser.add_argument("--delay", type=float, default=2.0,
                        help="Seconds to wait between batches in stream mode (default: 2.0)")
    parser.add_argument("--limit", type=int, default=None,
                        help="Maximum number of rows to produce (default: all)")
    args = parser.parse_args()

    producer = Producer({"bootstrap.servers": KAFKA_BOOTSTRAP})

    with open(CSV_PATH, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    if args.limit:
        rows = rows[:args.limit]

    total = len(rows)
    print(f"Producing {total} messages to '{KAFKA_TOPIC}' (mode={args.mode})")

    sent = 0
    for i, row in enumerate(rows):
        message = json.dumps({
            "pair_id": row["pair_id"],
            "customer_text": row["customer_text"],
            "brand_text": row["brand_text"],
            "brand_author": row["brand_author"],
            "created_at": row["created_at"],
        })
        producer.produce(
            KAFKA_TOPIC,
            key=row["pair_id"],
            value=message.encode("utf-8"),
            callback=delivery_report,
        )
        sent += 1

        if sent % 1000 == 0:
            producer.flush()
            print(f"  Sent {sent}/{total}")

        if args.mode == "stream" and sent % args.batch_size == 0:
            producer.flush()
            print(f"  Sent batch ({sent}/{total}), sleeping {args.delay}s...")
            time.sleep(args.delay)

    producer.flush()
    print(f"Done. Produced {sent} messages to '{KAFKA_TOPIC}'")


if __name__ == "__main__":
    main()
