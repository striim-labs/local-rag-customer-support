#!/bin/bash
# scripts/demo.sh — Orchestrate the full RAG pipeline demo
set -e

echo "============================================"
echo "  Local RAG Customer Support Demo"
echo "============================================"
echo ""

# Step 1: Start all services
echo "[1/5] Starting all services..."
docker compose up -d
echo "  Waiting for services to be healthy..."

# Step 2: Wait for health checks
echo "[2/5] Checking service health..."
until curl -sf http://localhost:9200/_cluster/health > /dev/null 2>&1; do
    echo "  Waiting for Elasticsearch..."
    sleep 3
done
echo "  Elasticsearch: healthy"

until curl -sf http://localhost:11434/api/tags > /dev/null 2>&1; do
    echo "  Waiting for Ollama..."
    sleep 3
done
echo "  Ollama: ready"

# Step 3: Ensure LLM model is pulled
echo "[3/5] Checking LLM model..."
MODEL="${LLM_MODEL:-llama3.2:1b}"
if ! docker compose exec ollama ollama list 2>/dev/null | grep -q "$MODEL"; then
    echo "  Pulling $MODEL..."
    docker compose exec ollama ollama pull "$MODEL"
else
    echo "  $MODEL already available"
fi

# Step 4: Check index state
echo "[4/5] Checking Elasticsearch index..."
DOC_COUNT=$(curl -sf http://localhost:9200/support-tickets/_count 2>/dev/null | python3 -c "import sys,json; print(json.load(sys.stdin).get('count',0))" 2>/dev/null || echo "0")

if [ "$DOC_COUNT" -lt 1000 ]; then
    echo "  Index has $DOC_COUNT docs. Running bulk load..."
    uv run python scripts/setup_es_index.py
    uv run python scripts/bulk_load.py --reset-index
else
    echo "  Index has $DOC_COUNT documents. Ready."
fi

# Step 5: Ready
echo "[5/5] Demo ready!"
echo ""
echo "============================================"
echo "  DEMO INSTRUCTIONS"
echo "============================================"
echo ""
echo "  Streamlit UI: http://localhost:8501"
echo ""
echo "  To start streaming new tickets (in a separate terminal):"
echo "    uv run python scripts/produce.py --mode stream --batch-size 5 --delay 3"
echo ""
echo "  Suggested queries to try:"
echo "    1. \"My internet connection keeps dropping every few minutes\""
echo "    2. \"How do I get a refund for a cancelled flight?\""
echo "    3. \"Spotify won't let me log in to my account\""
echo "    4. \"I was charged twice for my order\""
echo "    5. \"My package hasn't arrived and it's been two weeks\""
echo ""
echo "  KEY DEMO MOMENT:"
echo "    1. Start the producer in stream mode (see command above)"
echo "    2. Watch tickets appear in the producer terminal"
echo "    3. Wait 5-10 seconds for ingestion"
echo "    4. Query about a topic from the streamed tickets"
echo "    5. The answer will reference the freshly-ingested ticket"
echo ""
echo "  To stop everything: docker compose down"
echo "============================================"
