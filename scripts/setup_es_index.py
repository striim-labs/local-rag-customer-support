"""Create (or recreate) the support-tickets Elasticsearch index with dense_vector mapping."""

import json
import os
import urllib.request
import urllib.error

ES_HOST = os.environ.get("ES_HOST", "http://localhost:9200")
ES_INDEX = os.environ.get("ES_INDEX", "support-tickets")
MAPPING_FILE = os.path.join(os.path.dirname(__file__), "..", "config", "es-index-mapping.json")


def request(method: str, path: str, body: bytes | None = None) -> tuple[int, dict]:
    """Send an HTTP request to Elasticsearch and return (status_code, response_json)."""
    url = f"{ES_HOST}/{path}"
    req = urllib.request.Request(url, data=body, method=method)
    req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def main() -> None:
    # Load mapping
    with open(MAPPING_FILE) as f:
        mapping = json.load(f)

    # Delete index if it exists
    status, resp = request("DELETE", ES_INDEX)
    if status == 200:
        print(f"Deleted existing index '{ES_INDEX}'")
    elif status == 404:
        print(f"Index '{ES_INDEX}' does not exist, creating fresh")
    else:
        print(f"Unexpected response on DELETE: {status} {resp}")

    # Create index with mapping
    body = json.dumps(mapping).encode()
    status, resp = request("PUT", ES_INDEX, body)
    if status == 200:
        print(f"Created index '{ES_INDEX}' with dense_vector mapping (384 dims, cosine)")
    else:
        print(f"Failed to create index: {status} {resp}")
        raise SystemExit(1)

    # Verify
    status, resp = request("GET", f"{ES_INDEX}/_count")
    print(f"Document count: {resp.get('count', 'unknown')}")


if __name__ == "__main__":
    main()
