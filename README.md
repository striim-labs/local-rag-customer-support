# Real-Time Local RAG Pipeline for Customer Support Knowledge Retrieval

A fully local Retrieval-Augmented Generation (RAG) system that enables customer support engineers to query a continuously updated knowledge base of historical support tickets using natural language. Answers are grounded in specific past resolutions with citations, all without any data leaving the network.

Built as a proof of concept for [Striim](https://www.striim.com/)'s streaming data platform, demonstrating how real-time data integration can power AI-driven knowledge retrieval that meets strict security, privacy, and compliance requirements.

## Overview

When a support engineer receives a new ticket, they can paste the issue description into the RAG assistant. The system performs a semantic search against all historical tickets, evaluates each result for relevance using a Chain-of-Note assessment, and generates a synthesized response citing specific past tickets and their resolutions.

**Key capabilities:**

- **Semantic search** over 10,000+ customer support conversation pairs using Elasticsearch kNN vector search
- **Hybrid retrieval** combining dense vector (kNN) and sparse keyword (BM25) search for improved precision
- **Chain-of-Note filtering** — an intermediate LLM evaluation step that rates each retrieved ticket's relevance before answer generation, reducing noise and improving answer quality
- **Streaming LLM responses** — tokens appear in real time as the answer is generated
- **Real-time knowledge base updates** — new tickets streamed through Kafka become searchable within seconds
- **Fully local** — all models, data, and inference run on your machine. No external API calls

## Architecture

```
                          ┌──────────────────────────┐
                          │   Kafka (KRaft mode)     │
                          │   Message Broker          │
                          └────────┬─────────────────┘
                                   │
            ┌──────────────────────┼──────────────────────┐
            │                      │                      │
   ┌────────▼────────┐   ┌────────▼────────┐            │
   │  Kafka Producer  │   │ Ingestion       │            │
   │  (scripts/       │   │ Consumer        │            │
   │   produce.py)    │   │ (embed + index) │            │
   └─────────────────┘   └────────┬────────┘            │
                                   │                      │
                          ┌────────▼────────┐            │
                          │ Elasticsearch   │            │
                          │ 9.x Vector      │            │
                          │ Store (kNN +    │            │
                          │ BM25)           │            │
                          └────────┬────────┘            │
                                   │                      │
                          ┌────────▼────────┐   ┌────────▼────────┐
                          │  Retriever      │   │  Ollama          │
                          │  (hybrid search)│   │  (llama3.2:1b)   │
                          └────────┬────────┘   └────────┬─────────┘
                                   │                      │
                          ┌────────▼────────┐            │
                          │  Chain-of-Note  ├────────────┘
                          │  (LLM call #1)  │   LLM evaluates relevance
                          └────────┬────────┘
                                   │
                          ┌────────▼────────┐
                          │  Generator      ├────────────┘
                          │  (LLM call #2)  │   LLM generates answer
                          └────────┬────────┘
                                   │
                          ┌────────▼────────┐
                          │  Streamlit UI   │
                          │  (port 8501)    │
                          └─────────────────┘
```

| Component | Technology | Role |
|-----------|-----------|------|
| Message Broker | Apache Kafka (KRaft) | Streams ticket events from producers to consumers |
| Vector Store | Elasticsearch 9.x | Stores documents with dense vector embeddings; handles kNN + BM25 hybrid search |
| Embedding Model | all-MiniLM-L6-v2 (384 dims) | Converts text into vector embeddings via sentence-transformers |
| Local LLM | Ollama serving llama3.2:1b | Generates answers and evaluates ticket relevance (Chain-of-Note) |
| Ingestion Service | Python (Kafka consumer) | Consumes events from Kafka, generates embeddings, indexes into Elasticsearch |
| Query Interface | Streamlit (Python) | Web-based chat UI with citations, CoN analysis, and streaming responses |

## Dataset

The system uses the [Customer Support on Twitter](https://www.kaggle.com/datasets/thoughtvector/customer-support-on-twitter) dataset from Kaggle — over 2.8 million tweets exchanged between customers and support agents from major brands (Amazon, Apple, Uber, Delta, Spotify, Comcast, and dozens more). The raw tweets are preprocessed into ~1.1 million customer-brand conversation pairs, of which 10,000 are sampled for the proof of concept.

## Project Structure

```
local-rag-customer-support/
├── config/
│   ├── es-index-mapping.json       # Elasticsearch index schema (dense_vector + text fields)
│   └── kafka-topics.json           # Kafka topic configuration reference
├── data/
│   ├── raw/                        # Raw Kaggle CSV (gitignored)
│   └── processed/                  # Conversation pairs CSV (gitignored)
├── docker/
│   ├── ingestion/Dockerfile        # Containerized Kafka consumer
│   └── query/Dockerfile            # Containerized Streamlit app
├── scripts/
│   ├── preprocess.py               # Raw tweets -> conversation pairs
│   ├── create_topics.sh            # Create Kafka topic
│   ├── setup_es_index.py           # Create ES index with vector mapping
│   ├── bulk_load.py                # Bulk-load 10k docs into ES (bypasses Kafka)
│   ├── produce.py                  # Kafka producer (bulk + stream modes)
│   ├── pull_models.sh              # Pull LLM models into Ollama
│   ├── demo.sh                     # Full demo orchestration script
│   ├── eval_models.py              # LLM model evaluation/comparison
│   ├── verify_end2end.py           # test script
│   ├── verify_llm.py               # test script
│   ├── verify_CoN.py               # test script
│   └── verify_enhancedCoN.py       # test_script
├── services/
│   ├── ingestion/
│   │   ├── __init__.py
│   │   ├── embedder.py             # Shared embedding utility (sentence-transformers)
│   │   └── consumer.py             # Kafka consumer: embed + index into ES
│   └── query/
│       ├── __init__.py
│       ├── ollama_client.py        # HTTP client for Ollama (buffered + streaming)
│       ├── retriever.py            # Hybrid kNN + BM25 search
│       ├── chain_of_note.py        # CoN relevance filtering with domain awareness
│       ├── generator.py            # Answer generation with citations
│       └── app.py                  # Streamlit chat UI
├── docker-compose.yml
├── pyproject.toml
├── .env.example
└── .gitignore
```

---

## Local Installation

### Prerequisites

- **OS:** macOS, Linux, or WSL2 on Windows
- **RAM:** 8 GB minimum (16 GB recommended)
- **CPU:** 8+ cores recommended (LLM inference is CPU-bound)
- **Disk:** ~10 GB free (Docker images, LLM models, Elasticsearch data)
- **Docker Desktop** (or Docker Engine + Docker Compose v2)

### Step 1: Install uv (Python package manager)

[uv](https://docs.astral.sh/uv/) manages the Python environment and dependencies. Install it with:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Restart your terminal (or `source ~/.zshrc` / `source ~/.bashrc`) so `uv` is on your PATH. Verify:

```bash
uv --version
```

### Step 2: Install Docker

If you don't already have Docker installed:

- **macOS:** Download and install [Docker Desktop](https://www.docker.com/products/docker-desktop/)
- **Linux:** Follow the [Docker Engine install guide](https://docs.docker.com/engine/install/) for your distro
- **Windows:** Install [Docker Desktop with WSL2 backend](https://docs.docker.com/desktop/install/windows-install/)

Verify Docker and Docker Compose are available:

```bash
docker --version
docker compose version
```

> **Note:** Ensure Docker Desktop is running (or the Docker daemon is started on Linux) before proceeding.

### Step 3: Clone the repository

```bash
git clone <repository-url>
cd local-rag-customer-support
```

### Step 4: Set up the Python environment

uv will automatically create a virtual environment and install all dependencies (Python 3.13+):

```bash
uv sync
```

This installs: pandas, sentence-transformers (+ PyTorch), elasticsearch, confluent-kafka, streamlit, and requests.

### Step 5: Download and preprocess the dataset

1. Download the "Customer Support on Twitter" CSV from [Kaggle](https://www.kaggle.com/datasets/thoughtvector/customer-support-on-twitter).
2. Place the file at `data/raw/twcs.csv`.
3. Run the preprocessing script to generate conversation pairs:

```bash
uv run python scripts/preprocess.py
```

This produces:
- `data/processed/conversations.csv` — 10,000 sampled conversation pairs (used by the pipeline)
- `data/processed/conversations_all.csv` — all 1.1M pairs (for experimentation)

### Step 6: Start infrastructure services

Bring up Kafka, Elasticsearch, and Ollama via Docker Compose:

```bash
docker compose up -d kafka elasticsearch ollama
```

Wait for all three services to become healthy:

```bash
docker compose ps
```

All three should show `healthy` status. This may take 30-60 seconds on first start.

Verify connectivity:

```bash
# Elasticsearch
curl http://localhost:9200

# Kafka (should return without error)
docker compose exec kafka /opt/kafka/bin/kafka-topics.sh --bootstrap-server localhost:9092 --list
```

### Step 7: Create the Kafka topic

```bash
bash scripts/create_topics.sh
```

This creates the `support-tickets` topic with 1 partition.

### Step 8: Create the Elasticsearch index

```bash
uv run python scripts/setup_es_index.py
```

This creates the `support-tickets` index with the dense vector mapping (384 dimensions, cosine similarity) required for kNN search.

### Step 9: Bulk-load documents into Elasticsearch

Embed all 10,000 conversation pairs and index them into Elasticsearch:

```bash
uv run python scripts/bulk_load.py --reset-index
```

This takes approximately 30-60 seconds on a modern machine (CPU-bound embedding). When complete, verify:

```bash
curl http://localhost:9200/support-tickets/_count
# Expected: {"count":10000, ...}
```

### Step 10: Pull the LLM model

Download the LLM into Ollama:

```bash
bash scripts/pull_models.sh
```

This pulls `llama3.2:1b` (~1.3 GB) and any other evaluation models. The model is cached in a Docker volume and persists across container restarts.

### Step 11: Launch the Streamlit UI

```bash
uv run streamlit run services/query/app.py
```

Open `http://localhost:8501` in your browser. Try queries like:

- "My internet connection keeps dropping every few minutes"
- "How do I get a refund for a cancelled flight?"
- "Spotify won't let me log in to my account"

---

## Running the Full Demo

The demo script automates all setup steps and prints instructions:

```bash
bash scripts/demo.sh
```

To demonstrate **real-time knowledge base updates** (the key demo moment):

```bash
# Terminal 1: Streamlit UI (already running from demo.sh or Step 12)
uv run streamlit run services/query/app.py

# Terminal 2: Start the Kafka consumer for real-time ingestion
uv run python services/ingestion/consumer.py

# Terminal 3: Stream new tickets into Kafka
uv run python scripts/produce.py --mode stream --batch-size 5 --delay 3
```

Watch tickets appear in the producer terminal, wait a few seconds, then query about that ticket's content in the Streamlit UI. The answer will reference the freshly-ingested ticket.

---

## Configuration

All configuration is via environment variables. Copy `.env.example` to `.env` to override defaults:

```bash
cp .env.example .env
```

| Variable | Default | Description |
|----------|---------|-------------|
| `KAFKA_BOOTSTRAP_SERVERS` | `localhost:9092` | Kafka broker address |
| `KAFKA_TOPIC` | `support-tickets` | Kafka topic name |
| `ES_HOST` | `http://localhost:9200` | Elasticsearch URL |
| `ES_INDEX` | `support-tickets` | Elasticsearch index name |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Sentence-transformers model for embeddings |
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama API URL |
| `LLM_MODEL` | `llama3.2:1b` | Ollama model for answer generation and CoN |
| `RAG_TOP_K` | `8` | Number of tickets retrieved per query |
| `CON_ENABLED` | `true` | Enable/disable Chain-of-Note filtering |
| `HYBRID_ENABLED` | `true` | Enable/disable hybrid kNN + BM25 search |

---

## Dockerized Deployment

To run the entire stack (infrastructure + application services) in Docker:

```bash
# Build the application images
docker compose build ingestion query

# Start all 5 services
docker compose up -d

# Verify all services are healthy
docker compose ps
```

The Streamlit UI will be available at `http://localhost:8501`. The ingestion consumer runs automatically, listening for messages on the Kafka topic.

> **Note:** The Docker images use CPU-only PyTorch to minimize image size. The `all-MiniLM-L6-v2` embedding model is pre-baked into both images during build.

To stop everything:

```bash
docker compose down
```

To also remove persisted data (Elasticsearch index, Ollama models):

```bash
docker compose down -v
```

---

## Stopping and Restarting

```bash
# Stop all services (data persisted in volumes)
docker compose down

# Restart services (data preserved)
docker compose up -d kafka elasticsearch ollama

# Full teardown including data
docker compose down -v
```

---

## How It Works

### Data Flow

1. **Preprocessing** — Raw tweets are paired into customer inquiry + brand response conversations
2. **Embedding** — Each conversation pair is embedded into a 384-dimensional vector using `all-MiniLM-L6-v2`
3. **Indexing** — Documents are indexed into Elasticsearch with both the vector embedding and original text
4. **Query** — A user's natural language question is embedded with the same model
5. **Hybrid Retrieval** — Elasticsearch combines kNN vector search with BM25 full-text search to find the top-k most relevant tickets
6. **Chain-of-Note Evaluation** — The LLM rates each retrieved ticket's relevance (HIGH/MEDIUM/LOW) with domain-aware industry filtering; only HIGH tickets proceed
7. **Answer Generation** — The LLM generates a synthesized answer grounded in the filtered tickets, with citations streamed to the UI in real time

### Chain-of-Note (CoN)

Based on the research paper "Chain-of-Note: Enhancing Robustness in Retrieval-Augmented Language Models" (Yu et al., EMNLP 2024), the CoN step adds an intermediate relevance assessment between retrieval and generation. Each retrieved ticket is evaluated for relevance to the current query, and only high-relevance tickets are passed to the answer generator. This reduces noise in the LLM's context window and produces more focused, accurate answers.

The implementation includes domain-aware filtering using a static brand-to-industry mapping (105 brands across ~20 industries), preventing cross-domain false positives (e.g., an Xbox game refund ticket being used to answer a flight cancellation refund query).

### Hybrid Search

The retriever combines two search strategies:
- **kNN (dense vector):** Captures semantic similarity — "my internet keeps dropping" matches "wifi goes out every day" despite different keywords
- **BM25 (sparse keyword):** Boosts results sharing specific terms — "cancelled flight refund" prioritizes airline tickets over generic refund mentions

BM25 scores are dampened with a 0.3 boost factor to prevent keyword-only matches from dominating the combined ranking.

---

## Acknowledgments

- Dataset: [Customer Support on Twitter](https://www.kaggle.com/datasets/thoughtvector/customer-support-on-twitter) by Thought Vector (Kaggle)
- Chain-of-Note: Yu et al., "Chain-of-Note: Enhancing Robustness in Retrieval-Augmented Language Models," EMNLP 2024
