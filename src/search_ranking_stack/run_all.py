"""
Run all stages, score the ranking after each one, and write the results.

Entry point: `uv run run-all`
"""

import argparse
import sys
from pathlib import Path

from rich.console import Console

from .config import ESCI_DIR, RESULTS_DIR
from .data_loader import ESCIData, Ranking, load_esci
from .evaluate import analyze_label_ranking, count_changes, evaluate, ndcg_per_query
from .one_query import follow_query, print_query, save_query, select_query
from .stages import run_bm25, run_cross_encoder, run_dense, run_hybrid_rrf, run_llm_rerank
from .stages.s05_llm_rerank import BACKENDS, connect
from .visualize import (
    plot_comparison,
    plot_label_distribution,
    print_changes,
    print_label_distribution,
    print_table,
    save_metrics,
    save_per_query,
)

console = Console()

BM25, DENSE, HYBRID = "BM25", "Dense Bi-Encoder", "Hybrid (RRF)"
CROSS_ENCODER, LLM = "+ Cross-Encoder", "+ LLM Reranker"

# The pairs of stages that are compared query by query.
STEPS = [(BM25, HYBRID), (DENSE, HYBRID), (HYBRID, CROSS_ENCODER), (CROSS_ENCODER, LLM)]


def run_stages(data: ESCIData, llm_mode: str | None) -> tuple[dict[str, Ranking], int]:
    """Return the ranking after each stage, and the number of unusable answers of the LLM."""
    rankings = {BM25: run_bm25(data), DENSE: run_dense(data)}
    rankings[HYBRID] = run_hybrid_rrf(rankings[BM25], rankings[DENSE])
    rankings[CROSS_ENCODER] = run_cross_encoder(data, rankings[HYBRID])
    fallbacks = 0
    if llm_mode:
        rankings[LLM], fallbacks = run_llm_rerank(data, rankings[CROSS_ENCODER], llm_mode)
    return rankings, fallbacks


def report_scores(
    data: ESCIData, rankings: dict[str, Ranking], fallbacks: int, folder: Path
) -> None:
    """Print the scores and write them, with two charts, to `folder`."""
    all_metrics = {stage: evaluate(data.qrels, results) for stage, results in rankings.items()}
    if LLM in all_metrics:
        all_metrics[LLM]["fallback_rate"] = fallbacks / len(data.queries)
    per_query = {stage: ndcg_per_query(data.qrels, results) for stage, results in rankings.items()}
    label_dist = {
        stage: analyze_label_ranking(data.qrels, results) for stage, results in rankings.items()
    }

    print_table(all_metrics)
    print_changes(
        {
            f"{before} → {after}": count_changes(per_query[before], per_query[after])
            for before, after in STEPS
            if after in per_query
        }
    )
    print_label_distribution(label_dist)

    folder.mkdir(parents=True, exist_ok=True)
    save_metrics(all_metrics, folder / "metrics.json")
    save_per_query(per_query, folder / "per_query_ndcg.json")
    charts = {
        "metrics_comparison.png": plot_comparison(all_metrics),
        "label_distribution.png": plot_label_distribution(label_dist),
    }
    for name, figure in charts.items():
        figure.savefig(folder / name, dpi=150, bbox_inches="tight")
    console.print(f"\nScores, scores per query and two charts: {folder}", soft_wrap=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        usage="uv run run-all [options]",
        description="Run all stages, score the ranking after each one, and write the results.",
    )
    parser.add_argument(
        "--llm-mode",
        choices=list(BACKENDS),
        help="add the LLM stage: a model in Ollama, Claude (api) or a Hugging Face model (local)",
    )
    parser.add_argument(
        "--query",
        metavar="TEXT",
        help="run only this query and show the rank of its products after each stage",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=ESCI_DIR,
        metavar="FOLDER",
        help="folder with corpus.jsonl, queries.jsonl and qrels.jsonl (default: the ESCI sample)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        metavar="FOLDER",
        help="write the results here (default: results/, and with --query no file)",
    )
    return parser.parse_args()


def main() -> None:
    """Run the stages and report all queries, or follow one of them."""
    args = parse_args()
    try:
        data = load_esci(args.data)
        if args.llm_mode:
            connect(args.llm_mode)  # a missing model stops the run here, before the slow stages
    except (FileNotFoundError, RuntimeError) as error:
        sys.exit(f"Error: {error}")

    if args.query:
        data = select_query(data, args.query)
        result = follow_query(data, run_stages(data, args.llm_mode)[0])
        print_query(result)
        if args.out:
            console.print(f"Saved: {save_query(result, args.out)}", soft_wrap=True)
    else:
        rankings, fallbacks = run_stages(data, args.llm_mode)
        report_scores(data, rankings, fallbacks, args.out or RESULTS_DIR)


if __name__ == "__main__":
    main()
