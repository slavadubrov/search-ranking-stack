"""Stand-ins for the models and a small shop, so that the tests download nothing."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
import pytest

from search_ranking_stack.stages import s02_dense, s04_cross_encoder, s05_llm_rerank

WORDS = ["phone", "case", "folder", "zenfone", "red"]


class WordEncoder:
    """Counts a few words. `texts` keeps what was encoded."""

    texts: list[str] = []

    def __init__(self, name, revision=None):
        pass

    def encode(self, texts, **_):
        WordEncoder.texts += texts
        vectors = np.array(
            [[text.lower().split().count(w) + 0.01 for w in WORDS] for text in texts]
        )
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


class WordPairScorer:
    """The score of a pair is the number of query words in the product text, minus 1."""

    def __init__(self, name, revision=None):
        pass

    def predict(self, pairs, **_):
        return np.array([len({*q.lower().split()} & {*t.lower().split()}) - 1.0 for q, t in pairs])


@pytest.fixture
def models(monkeypatch):
    """Replace the two Hugging Face models."""
    monkeypatch.setattr(WordEncoder, "texts", [])
    monkeypatch.setattr(s02_dense, "SentenceTransformer", WordEncoder)
    monkeypatch.setattr(s04_cross_encoder, "CrossEncoder", WordPairScorer)
    return WordEncoder


@pytest.fixture
def shop(tmp_path) -> Path:
    """Write four products, two queries and their labels as JSONL files."""
    products = {
        "p1": "Zenfone 6 phone",
        "p2": "Case for the Zenfone 6",
        "p3": "6 plastic folder set",
        "p4": "Red folder",
    }
    rows = {
        "corpus": [{"product_id": k, "product_text": v} for k, v in products.items()],
        "queries": [
            {"query_id": 1, "query": "zenfone 6 phone"},
            {"query_id": 2, "query": "red folder"},
        ],
        "qrels": [
            {"query_id": 1, "product_id": "p1", "relevance": 3},
            {"query_id": 1, "product_id": "p2", "relevance": 1},
            {"query_id": 2, "product_id": "p4", "relevance": 3},
        ],
    }
    folder = tmp_path / "shop"
    folder.mkdir()
    for name, content in rows.items():
        text = "".join(json.dumps(row) + "\n" for row in content)
        (folder / f"{name}.jsonl").write_text(text, encoding="utf-8")
    return folder


@pytest.fixture
def ollama(monkeypatch):
    """Start a server that answers like Ollama, with (status, body) from `replies`."""

    class Server(HTTPServer):
        replies: list[tuple[int, dict]] = [(200, {"response": "[1]"})]
        prompts: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            server.prompts.append(body["prompt"])
            status, reply = server.replies.pop(0) if len(server.replies) > 1 else server.replies[0]
            self.send_response(status)
            self.end_headers()
            self.wfile.write(json.dumps(reply).encode())

        def log_message(self, *_):
            pass

    server = Server(("127.0.0.1", 0), Handler)
    server.replies, server.prompts = list(Server.replies), []
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(s05_llm_rerank, "OLLAMA_BASE_URL", f"http://127.0.0.1:{server.server_port}")
    s05_llm_rerank.connect.cache_clear()
    yield server
    server.shutdown()
    server.server_close()
    s05_llm_rerank.connect.cache_clear()
