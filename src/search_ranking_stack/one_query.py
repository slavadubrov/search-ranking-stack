"""Follow one query through the stages: which products did it find, and at which rank?"""

import json
import re
from dataclasses import replace
from pathlib import Path

from rich.console import Console

from .data_loader import ESCIData, Ranking
from .evaluate import label_name, ndcg_per_query
from .stages.s04_cross_encoder import sorted_candidates

console = Console()

SHORT_NAMES = {
    "Dense Bi-Encoder": "Dense",
    "Hybrid (RRF)": "Hybrid",
    "+ Cross-Encoder": "Cross-Enc.",
    "+ LLM Reranker": "LLM",
}


def select_query(data: ESCIData, text: str) -> ESCIData:
    """Keep only this query. A query that is not in the data is searched, too, but has no labels."""
    for query_id, query in data.queries.items():
        if query.casefold() == text.strip().casefold():
            grades = data.qrels.get(query_id, {})
            return replace(data, queries={query_id: query}, qrels={query_id: grades})
    return replace(data, queries={"new": text}, qrels={})


def follow_query(data: ESCIData, rankings: dict[str, Ranking], top_k: int = 10) -> dict:
    """Return the rank after each stage of every product that one stage put in its first `top_k`.

    The products come in the order of the last stage. A rank of None means: not in the results.
    """
    [(query_id, text)] = data.queries.items()
    ranks: dict[str, dict[str, int]] = {}
    for stage, results in rankings.items():
        candidates = sorted_candidates(results[query_id], len(results[query_id]))
        ranks[stage] = {product_id: i for i, (product_id, _) in enumerate(candidates, start=1)}

    last = list(ranks.values())[-1]
    shown = {p for by_product in ranks.values() for p, rank in by_product.items() if rank <= top_k}
    return {
        "query": text,
        "ndcg_at_10": {
            stage: round(score, 4)
            for stage, results in rankings.items()
            for score in ndcg_per_query(data.qrels, results).values()
        },
        "products": [
            {
                "product_id": product_id,
                "title": data.corpus_meta[product_id]["product_title"]
                or data.corpus[product_id][:100],
                "label": label_name(data.qrels.get(query_id, {}), product_id),
                "ranks": {stage: by_product.get(product_id) for stage, by_product in ranks.items()},
            }
            for product_id in sorted(shown, key=lambda p: (last.get(p, len(last) + 1), p))
        ],
    }


def print_query(result: dict, top_k: int = 3) -> None:
    """Print the products that one stage put in its first `top_k`, one line each."""
    stages = list(result["products"][0]["ranks"])
    names = [SHORT_NAMES.get(stage, stage) for stage in stages]

    def line(cells: list[str], label: str, product: str = "") -> str:
        columns = [f"{cell:>{len(name) + 2}}" for cell, name in zip(cells, names, strict=True)]
        return f"{''.join(columns)}  {label:<11} {product}"[: console.width]

    print(f'\n"{result["query"]}": rank after each stage\n')
    print(line(names, "Label", "Product"))
    for product in result["products"]:
        ranks = [product["ranks"][stage] for stage in stages]
        if any(rank and rank <= top_k for rank in ranks):
            print(line([str(rank or "-") for rank in ranks], product["label"], product["title"]))
    if result["ndcg_at_10"]:
        print("\n" + line([f"{score:.2f}" for score in result["ndcg_at_10"].values()], "NDCG@10"))
    print("\n- : not among the 100 results of this stage")


def save_query(result: dict, folder: Path) -> Path:
    """Write the result to `example_<query>.json`."""
    name = re.sub(r"\W+", "_", result["query"].casefold()).strip("_")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"example_{name}.json"
    path.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return path
