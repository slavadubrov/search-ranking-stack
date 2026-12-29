"""Print the scores as tables, draw two charts, and write the result files."""

import json
from pathlib import Path

from matplotlib.axes import Axes
from matplotlib.figure import Figure
from rich.console import Console
from rich.table import Table

console = Console()

METRIC_NAMES = {"ndcg_cut_10": "NDCG@10", "recip_rank": "MRR", "recall_100": "Recall@100"}
METRIC_COLORS = {"ndcg_cut_10": "#3498db", "recip_rank": "#e67e22", "recall_100": "#27ae60"}
LABEL_COLORS = {
    "Exact": "#27ae60",
    "Substitute": "#3498db",
    "Complement": "#f39c12",
    "Irrelevant": "#e74c3c",
    "Not judged": "#bdc3c7",
}


def _style(ax: Axes, title: str, ylabel: str, stages: list[str]) -> None:
    ax.set_title(title, fontsize=14, fontweight="bold", pad=20)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_xticks(range(len(stages)), stages, rotation=15, ha="right")
    ax.set_ylim(0, 1.0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1))


def plot_comparison(all_metrics: dict[str, dict[str, float]]) -> Figure:
    """Draw three bars per stage: NDCG@10, MRR and Recall@100."""
    figure = Figure(figsize=(12, 6))
    ax = figure.subplots()
    for i, (metric, name) in enumerate(METRIC_NAMES.items()):
        positions = [stage + (i - 1) * 0.25 for stage in range(len(all_metrics))]
        values = [scores[metric] for scores in all_metrics.values()]
        bars = ax.bar(positions, values, 0.25, label=name, color=METRIC_COLORS[metric])
        ax.bar_label(bars, fmt="%.3f", fontsize=8, padding=2)
    _style(ax, "Scores after each stage", "Score", list(all_metrics))
    return figure


def plot_label_distribution(label_dist: dict[str, dict[str, float]]) -> Figure:
    """Draw one stacked bar per stage: the labels of the first ten products."""
    figure = Figure(figsize=(10, 6))
    ax = figure.subplots()
    bottom = [0.0] * len(label_dist)
    for label, color in LABEL_COLORS.items():
        values = [shares[label] for shares in label_dist.values()]
        ax.bar(range(len(label_dist)), values, 0.6, bottom=bottom, label=label, color=color)
        bottom = [b + v for b, v in zip(bottom, values, strict=True)]
    _style(ax, "Labels of the first ten products", "Share of products", list(label_dist))
    return figure


def _print_rows(title: str, columns: list[str], rows: list[list[str]]) -> None:
    """Print a table. The first column is text, the others are numbers."""
    table = Table(title=title, title_justify="left")
    for i, column in enumerate(columns):
        table.add_column(column, justify="right" if i else "left")
    for row in rows:
        table.add_row(*row)
    console.print()
    console.print(table)


def print_table(all_metrics: dict[str, dict[str, float]]) -> None:
    """Print the three scores of each stage."""
    _print_rows(
        "Scores",
        ["Stage", *METRIC_NAMES.values()],
        [[s, *(f"{m[k]:.4f}" for k in METRIC_NAMES)] for s, m in all_metrics.items()],
    )


def print_changes(changes: dict[str, tuple[int, int, int]]) -> None:
    """Print how many queries each step made better and worse."""
    _print_rows(
        "Queries whose NDCG@10 changed",
        ["Step", "Better", "Same", "Worse"],
        [[step, *(str(n) for n in counts)] for step, counts in changes.items()],
    )


def print_label_distribution(label_dist: dict[str, dict[str, float]]) -> None:
    """Print the labels of the first ten products after each stage."""
    _print_rows(
        "Labels of the first ten products",
        ["Stage", *LABEL_COLORS],
        [[s, *(f"{d[label]:.1%}" for label in LABEL_COLORS)] for s, d in label_dist.items()],
    )


def save_metrics(all_metrics: dict[str, dict[str, float]], path: Path) -> None:
    """Write the scores of each stage as JSON."""
    path.write_text(json.dumps(all_metrics, indent=2) + "\n", encoding="utf-8")


def save_per_query(scores: dict[str, dict[str, float]], path: Path) -> None:
    """Write NDCG@10 of every query after each stage, one query per line."""
    lines = []
    for query_id in next(iter(scores.values())):
        row = {stage: round(by_query[query_id], 4) for stage, by_query in scores.items()}
        lines.append(f'"{query_id}": {json.dumps(row)}')
    path.write_text("{\n" + ",\n".join(lines) + "\n}\n", encoding="utf-8")
