"""
Score a ranking against the labels.

- NDCG@10: are the best products at the top of the first ten? 1.0 is the best possible order.
- MRR: 1 / rank of the first product with a grade above 0, among up to 100 results.
- Recall@100: the share of the products with a grade above 0 that are among the 100 results.

A product without a label counts as grade 0. A query without results counts as 0.
"""

from collections import Counter

import pytrec_eval
from rich.console import Console

from .config import ESCI_LABEL_MAP, EVAL_METRICS
from .data_loader import Ranking
from .stages.s04_cross_encoder import sorted_candidates

console = Console()

NOT_JUDGED = "Not judged"
LABEL_NAMES = {grade: label for label, grade in ESCI_LABEL_MAP.items()}


def evaluate(
    qrels: dict[str, dict[str, int]], results: Ranking, metrics: set[str] | None = None
) -> dict[str, float]:
    """Return the mean of each metric over all judged queries.

    `metrics` holds names of pytrec_eval. The default is NDCG@10, MRR and Recall@100.
    """
    metrics = metrics or EVAL_METRICS
    missing = sum(not results.get(query_id) for query_id in qrels)
    if missing:
        console.print(f"{missing} judged queries have no results and count as zero.")

    scores = pytrec_eval.RelevanceEvaluator(qrels, metrics).evaluate(results)
    return {
        metric: sum(scores.get(query_id, {}).get(metric, 0.0) for query_id in qrels)
        / max(len(qrels), 1)
        for metric in sorted(metrics)
    }


def ndcg_per_query(qrels: dict[str, dict[str, int]], results: Ranking) -> dict[str, float]:
    """Return NDCG@10 of each judged query."""
    scores = pytrec_eval.RelevanceEvaluator(qrels, {"ndcg_cut_10"}).evaluate(results)
    return {query_id: scores.get(query_id, {}).get("ndcg_cut_10", 0.0) for query_id in qrels}


def count_changes(before: dict[str, float], after: dict[str, float]) -> tuple[int, int, int]:
    """Return how many queries got a better score, the same score and a worse score."""
    differences = [after[query_id] - before[query_id] for query_id in before]
    better = sum(d > 1e-9 for d in differences)
    worse = sum(d < -1e-9 for d in differences)
    return better, len(differences) - better - worse, worse


def label_name(grades: dict[str, int], product_id: str) -> str:
    """Return the label of a product for one query, or "Not judged"."""
    return LABEL_NAMES[grades[product_id]] if product_id in grades else NOT_JUDGED


def analyze_label_ranking(
    qrels: dict[str, dict[str, int]], results: Ranking, top_k: int = 10
) -> dict[str, float]:
    """Return the share of each label among the first `top_k` products of all queries."""
    counts = Counter(
        label_name(grades, product_id)
        for query_id, grades in qrels.items()
        for product_id, _ in sorted_candidates(results.get(query_id, {}), top_k)
    )
    return {
        label: counts[label] / max(counts.total(), 1) for label in [*ESCI_LABEL_MAP, NOT_JUDGED]
    }
