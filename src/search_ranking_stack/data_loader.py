"""Load products, queries and labels from three JSONL files."""

import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from rich.console import Console

from .config import ESCI_DIR

console = Console()

type Ranking = dict[
    str, dict[str, float]
]  # query_id → {product_id: score}, the best score is first


@dataclass
class ESCIData:
    """The products to search, the queries, and the grade of each judged product."""

    corpus: dict[str, str]  # product_id → text that the stages read
    corpus_meta: dict[str, dict]  # product_id → {product_title, product_brand, product_color}
    queries: dict[str, str]  # query_id → query text
    qrels: dict[str, dict[str, int]]  # query_id → {product_id: grade, 3 = Exact to 0 = Irrelevant}
    folder: Path = ESCI_DIR  # the stage with embeddings stores its vectors here


def _rows(path: Path) -> Iterator[dict]:
    with path.open(encoding="utf-8") as file:
        for line in file:
            yield json.loads(line)


def load_esci(data_dir: str | Path | None = None) -> ESCIData:
    """Load the three files from a folder. The default is the ESCI sample.

    Raises:
        FileNotFoundError: if the folder has no `corpus.jsonl`
    """
    folder = Path(data_dir) if data_dir else ESCI_DIR
    if not (folder / "corpus.jsonl").exists():
        raise FileNotFoundError(f"Dataset not found at {folder}. Run: uv run download-data")

    corpus: dict[str, str] = {}
    corpus_meta: dict[str, dict] = {}
    for row in _rows(folder / "corpus.jsonl"):
        product_id = str(row["product_id"])
        corpus[product_id] = row["product_text"]
        corpus_meta[product_id] = {
            k: row.get(k) for k in ("product_title", "product_brand", "product_color")
        }

    queries = {str(row["query_id"]): row["query"] for row in _rows(folder / "queries.jsonl")}

    qrels: dict[str, dict[str, int]] = {}
    for row in _rows(folder / "qrels.jsonl"):
        qrels.setdefault(str(row["query_id"]), {})[str(row["product_id"])] = int(row["relevance"])

    labels = sum(len(grades) for grades in qrels.values())
    console.print(
        f"{folder}: {len(corpus):,} products, {len(queries):,} queries, {labels:,} labels",
        soft_wrap=True,
    )
    return ESCIData(corpus, corpus_meta, queries, qrels, folder)
