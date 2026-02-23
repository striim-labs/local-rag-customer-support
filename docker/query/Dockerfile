FROM python:3.13-slim

WORKDIR /app

# Install Python dependencies (CPU-only PyTorch)
COPY pyproject.toml .
RUN pip install --no-cache-dir \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    . \
    && pip cache purge

# Pre-download embedding model
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

# Copy application code
COPY services/ services/

EXPOSE 8501

# Streamlit configuration: disable CORS and XSRF for containerized access
CMD ["streamlit", "run", "services/query/app.py", \
     "--server.address=0.0.0.0", \
     "--server.port=8501", \
     "--browser.gatherUsageStats=false"]
