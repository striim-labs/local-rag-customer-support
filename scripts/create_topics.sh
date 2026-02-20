#!/bin/bash
docker compose exec kafka /opt/kafka/bin/kafka-topics.sh \
  --bootstrap-server localhost:9092 \
  --create \
  --topic support-tickets \
  --partitions 1 \
  --replication-factor 1 \
  --if-not-exists
