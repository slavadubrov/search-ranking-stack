import json

import pandas as pd

from search_ranking_stack.data.download import PRODUCT_COLUMNS, write_sample


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_sample_keeps_all_products_of_the_drawn_queries(tmp_path):
    product = dict.fromkeys(PRODUCT_COLUMNS)
    pairs = pd.DataFrame(
        {
            **product,
            "query_id": query_id,
            "query": f"query {query_id}",
            "product_id": f"p{query_id}{i}",
            "product_title": "Phone",
            "product_brand": "Asus",
            "product_description": "x" * 600,
            "esci_label": label,
        }
        for query_id in range(5)
        for i, label in enumerate(["Exact", "Complement"])
    )
    write_sample(pairs, tmp_path, n_queries=2, seed=42)

    drawn = {row["query_id"] for row in rows(tmp_path / "queries.jsonl")}
    products = rows(tmp_path / "corpus.jsonl")
    labels = rows(tmp_path / "qrels.jsonl")
    assert len(drawn) == 2 and len(products) == 4
    assert {row["query_id"] for row in labels} == drawn
    assert [row["relevance"] for row in labels] == [3, 1, 3, 1]
    assert products[0]["product_text"] == "Phone Brand: Asus " + "x" * 500
