"""HTTP client for the local Ollama LLM API."""

import json
import os
from collections.abc import Iterator

import requests

OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
LLM_MODEL = os.environ.get("LLM_MODEL", "nchapman/dolphin3.0-qwen2.5:0.5b")
GENERATE_URL = f"{OLLAMA_HOST}/api/generate"


def generate(
    prompt: str,
    system: str | None = None,
    temperature: float = 0.3,
    max_tokens: int = 512,
) -> str:
    """Send a prompt to Ollama and return the generated text."""
    payload = {
        "model": LLM_MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": temperature,
            "num_predict": max_tokens,
        },
    }
    if system:
        payload["system"] = system

    try:
        resp = requests.post(GENERATE_URL, json=payload, timeout=60)
        resp.raise_for_status()
        return resp.json()["response"].strip()
    except requests.exceptions.ConnectionError:
        return "[ERROR] Cannot connect to Ollama. Is it running?"
    except requests.exceptions.Timeout:
        return "[ERROR] Ollama request timed out (60s)."
    except Exception as e:
        return f"[ERROR] Ollama call failed: {e}"


def generate_stream(
    prompt: str,
    system: str | None = None,
    temperature: float = 0.3,
    max_tokens: int = 512,
) -> Iterator[str]:
    """Send a prompt to Ollama and yield response tokens as they arrive."""
    payload = {
        "model": LLM_MODEL,
        "prompt": prompt,
        "stream": True,
        "options": {
            "temperature": temperature,
            "num_predict": max_tokens,
        },
    }
    if system:
        payload["system"] = system

    try:
        resp = requests.post(GENERATE_URL, json=payload, timeout=120, stream=True)
        resp.raise_for_status()
        for line in resp.iter_lines():
            if not line:
                continue
            data = json.loads(line)
            token = data.get("response", "")
            if token:
                yield token
            if data.get("done", False):
                break
    except requests.exceptions.ConnectionError:
        yield "[ERROR] Cannot connect to Ollama. Is it running?"
    except requests.exceptions.Timeout:
        yield "[ERROR] Ollama request timed out (120s)."
    except Exception as e:
        yield f"[ERROR] Ollama call failed: {e}"
