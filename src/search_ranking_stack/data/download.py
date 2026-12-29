"""
Download the Amazon ESCI dataset and take a sample of 500 queries.

Entry point: `uv run download-data`

Source: `tasksource/esci` on Hugging Face, Amazon's Shopping Queries Dataset with the product data
joined to each (query, product) pair.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import snapshot_download
from rich.console import Console

from ..config import (
    ESCI_DIR,
    ESCI_HF_DATASET,
    ESCI_LABEL_MAP,
    ESCI_LOCALE,
    ESCI_SEED,
    ESCI_TARGET_QUERIES,
    REVISIONS,
)

console = Console()

PRODUCT_COLUMNS = [
    "product_id",
    "product_title",
    "product_description",
    "product_bullet_point",
    "product_brand",
    "product_color",
]


def read_english_pairs() -> pd.DataFrame:
    """Download the train split (1.8 GB) and read the English (query, product) pairs.

    `small_version` marks the reduced version of ESCI, without the queries that its authors
    considered easy. The filter keeps the memory at 3 GB. The whole split needs 12 GB.
    """
    folder = snapshot_download(
        ESCI_HF_DATASET,
        repo_type="dataset",
        revision=REVISIONS.get(ESCI_HF_DATASET),
        allow_patterns="data/train-*.parquet",
    )
    return pd.read_parquet(
        sorted(Path(folder, "data").glob("train-*.parquet")),
        columns=["query_id", "query", "esci_label", *PRODUCT_COLUMNS],
        filters=[("product_locale", "==", ESCI_LOCALE), ("small_version", "==", 1)],
    )


def build_product_text(row: pd.Series) -> str:
    """Join title, brand, bullet points and the start of the description into one text."""
    parts = []
    if pd.notna(row.get("product_title")):
        parts.append(str(row["product_title"]))
    if pd.notna(row.get("product_brand")):
        parts.append(f"Brand: {row['product_brand']}")
    if pd.notna(row.get("product_bullet_point")):
        parts.append(str(row["product_bullet_point"]))
    if pd.notna(row.get("product_description")):
        parts.append(str(row["product_description"])[:500])
    return " ".join(parts)


def write_sample(pairs: pd.DataFrame, folder: Path, n_queries: int, seed: int) -> None:
    """Draw queries at random and write their products, texts and labels as JSONL files."""
    all_queries = pairs["query_id"].unique()
    rng = np.random.default_rng(seed)
    drawn = rng.choice(all_queries, size=min(n_queries, len(all_queries)), replace=False)
    sample = pairs[pairs["query_id"].isin(drawn)]

    products = sample[PRODUCT_COLUMNS].drop_duplicates(subset=["product_id"])
    products = products.assign(product_text=products.apply(build_product_text, axis=1))
    queries = sample[["query_id", "query"]].drop_duplicates(subset=["query_id"])
    labels = sample[["query_id", "product_id"]].assign(
        relevance=sample["esci_label"].map(ESCI_LABEL_MAP)
    )

    folder.mkdir(parents=True, exist_ok=True)
    products.to_json(folder / "corpus.jsonl", orient="records", lines=True)
    queries.to_json(folder / "queries.jsonl", orient="records", lines=True)
    labels.to_json(folder / "qrels.jsonl", orient="records", lines=True)

    # The source repeats some pairs with the product text of another country.
    pairs_once = sample.drop_duplicates(subset=["query_id", "product_id"])
    console.print(
        f"{folder}: {len(products):,} products, {len(queries):,} queries, "
        f"{len(pairs_once):,} labels",
        soft_wrap=True,
    )
    for label, share in pairs_once["esci_label"].value_counts(normalize=True).items():
        console.print(f"  {label:10} (grade {ESCI_LABEL_MAP[label]}): {share:.1%}")


def main() -> None:
    """Download the dataset and write the sample to `data/esci_sample/`."""
    argparse.ArgumentParser(
        description="Download Amazon ESCI (1.8 GB) and write a sample of 500 queries (24 MB) "
        "to data/esci_sample/."
    ).parse_args()
    console.print(f"Downloading {ESCI_HF_DATASET} from Hugging Face (1.8 GB, once)...")
    write_sample(read_english_pairs(), ESCI_DIR, ESCI_TARGET_QUERIES, ESCI_SEED)


if __name__ == "__main__":
    main()
