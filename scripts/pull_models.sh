#!/bin/bash
# Pull all candidate LLM models into Ollama for evaluation

echo "Pulling evaluation models..."

echo ""
echo "1/4: nchapman/dolphin3.0-qwen2.5:0.5b (baseline)"
docker compose exec ollama ollama pull nchapman/dolphin3.0-qwen2.5:0.5b

echo ""
echo "2/4: llama3.2:1b"
docker compose exec ollama ollama pull llama3.2:1b

echo ""
echo "3/4: llama3.2:3b"
docker compose exec ollama ollama pull llama3.2:3b

echo ""
echo "4/4: phi3:mini"
docker compose exec ollama ollama pull phi3:mini

echo ""
echo "Installed models:"
docker compose exec ollama ollama list
