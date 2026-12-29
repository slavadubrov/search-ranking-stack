"""
Stage 1a: BM25

Scores a product by the query words that its text contains.
"""

import time

import numpy as np
from rank_bm25 import BM25Okapi
from rich.console import Console

from ..config import TOP_K_RETRIEVAL
from ..data_loader import ESCIData, Ranking

console = Console()


def tokenize(text: str) -> list[str]:
    """Split at spaces. `headphones,` and `headphones` stay different words.

    `re.findall(r"\\w+", text.lower())` also removes the punctuation and scores better here.
    """
    return text.lower().split()


def run_bm25(data: ESCIData, top_k: int = TOP_K_RETRIEVAL) -> Ranking:
    """Return the `top_k` products with the highest BM25 score for each query."""
    console.print("\n[bold cyan]Stage 1a: BM25[/bold cyan]")
    start = time.time()

    product_ids = list(data.corpus)
    bm25 = BM25Okapi([tokenize(text) for text in data.corpus.values()])

    results: Ranking = {}
    for query_id, query_text in data.queries.items():
        scores = bm25.get_scores(tokenize(query_text))
        best = np.argsort(scores)[::-1][:top_k]
        results[query_id] = {product_ids[i]: float(scores[i]) for i in best}

    console.print(
        f"  Products: {len(product_ids):,}, queries: {len(results):,}, {time.time() - start:.1f}s"
    )
    return results
