"""
Stage 1b: Embeddings (dense bi-encoder)

Turns each product and each query into a vector and returns the products with the most similar
vectors. Different words can match, for example "sneakers" and "running shoes".
"""

import hashlib
import json
import time
from pathlib import Path

import numpy as np
from rich.console import Console
from sentence_transformers import SentenceTransformer

from ..config import BI_ENCODER_MODEL, REVISIONS, TOP_K_RETRIEVAL
from ..data_loader import ESCIData, Ranking

console = Console()


def embed_products(model: SentenceTransformer, data: ESCIData) -> np.ndarray:
    """Return one vector of length 1 per product, in the order of `data.corpus`.

    The vectors are stored next to the data, with a hash of the model and the products. If one of
    them changes, the hash differs and the products are encoded again.
    """
    path = Path(data.folder) / "corpus_embeddings.npz"
    revision = REVISIONS.get(BI_ENCODER_MODEL)
    content = json.dumps([BI_ENCODER_MODEL, revision, list(data.corpus.items())])
    content_hash = hashlib.sha256(content.encode()).hexdigest()

    if path.exists():
        with np.load(path) as stored:
            if str(stored["content_hash"]) == content_hash:
                console.print(f"  Products: vectors loaded from {path.name}")
                return stored["vectors"]

    start = time.time()
    vectors = model.encode(
        list(data.corpus.values()),
        batch_size=128,
        show_progress_bar=True,
        normalize_embeddings=True,  # the dot product is then the cosine similarity
        convert_to_numpy=True,
    )
    np.savez(path, vectors=vectors, content_hash=content_hash)
    console.print(
        f"  Products: {len(vectors):,}, {time.time() - start:.1f}s, stored in {path.name}"
    )
    return vectors


def run_dense(data: ESCIData, top_k: int = TOP_K_RETRIEVAL) -> Ranking:
    """Return the `top_k` products with the highest cosine similarity for each query."""
    console.print(f"\n[bold cyan]Stage 1b: Embeddings ({BI_ENCODER_MODEL})[/bold cyan]")
    model = SentenceTransformer(BI_ENCODER_MODEL, revision=REVISIONS.get(BI_ENCODER_MODEL))
    product_vectors = embed_products(model, data)

    start = time.time()
    query_vectors = model.encode(
        list(data.queries.values()),
        batch_size=128,
        show_progress_bar=False,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    similarity = np.dot(query_vectors, product_vectors.T)

    product_ids = list(data.corpus)
    results: Ranking = {}
    for query_id, scores in zip(data.queries, similarity, strict=True):
        best = np.argsort(scores)[::-1][:top_k]
        results[query_id] = {product_ids[i]: float(scores[i]) for i in best}

    console.print(f"  Queries: {len(results):,}, {time.time() - start:.1f}s")
    return results
