"""
Stage 1c: Reciprocal rank fusion (RRF)

Merges the BM25 list and the embedding list. The scores of the two have different scales, so RRF
reads only the ranks: a product gets 1 / (k + rank) from each list that contains it.
"""

import time
from collections import defaultdict

from rich.console import Console

from ..config import RRF_K, TOP_K_RETRIEVAL
from ..data_loader import Ranking

console = Console()


def reciprocal_rank_fusion(
    ranked_lists: list[Ranking], k: int = RRF_K, top_k: int = TOP_K_RETRIEVAL
) -> Ranking:
    """Merge several rankings of the same queries into one."""
    all_query_ids = set().union(*(results.keys() for results in ranked_lists))
    fused_results: Ranking = {}

    for query_id in all_query_ids:
        rrf_scores: dict[str, float] = defaultdict(float)
        for results in ranked_lists:
            ranked = sorted(results.get(query_id, {}).items(), key=lambda x: x[1], reverse=True)
            for rank, (doc_id, _score) in enumerate(ranked, start=1):
                rrf_scores[doc_id] += 1.0 / (k + rank)

        fused = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
        fused_results[query_id] = dict(fused[:top_k])

    return fused_results


def run_hybrid_rrf(
    bm25_results: Ranking,
    dense_results: Ranking,
    k: int = RRF_K,
    top_k: int = TOP_K_RETRIEVAL,
) -> Ranking:
    """Merge the BM25 and the embedding results."""
    console.print(f"\n[bold cyan]Stage 1c: Rank fusion (RRF, k={k})[/bold cyan]")
    start = time.time()
    results = reciprocal_rank_fusion([bm25_results, dense_results], k=k, top_k=top_k)
    console.print(f"  Queries: {len(results):,}, {time.time() - start:.2f}s")
    return results
