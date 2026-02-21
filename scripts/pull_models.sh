#!/bin/bash
# Pull the LLM completion model into Ollama (cached in ollama_data volume)
echo "Pulling nchapman/dolphin3.0-qwen2.5:0.5b..."
docker compose exec ollama ollama pull nchapman/dolphin3.0-qwen2.5:0.5b

echo ""
echo "Installed models:"
docker compose exec ollama ollama list
