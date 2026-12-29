# Search Ranking Stack

Run five search ranking methods one after another on 500 real Amazon queries, and score the results after each one.

BM25, embeddings, rank fusion, a cross-encoder, an LLM: which of them does your search need? This repository measures what each one adds,
with labels that people gave to the products. You can follow a single query through all five, or run your own products. It is the code for
the article [Search Ranking Stack: BM25, Embeddings, and Reranking](https://slavadubrov.com/blog/2026/02/08/search-ranking-stack/).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/zenphone-ranks.dark.svg">
  <img alt="Rank of three products for the search “zenphone 6” after each of five stages. The phone is not among the 100 results of BM25, then at rank 9, 23, 1 and 1. A case for the phone is at 2, 6, 1, 5 and 9. A pack of six folders is at rank 1 in BM25 and at 26 in the end." src="docs/diagrams/zenphone-ranks.svg" width="840">
</picture>

## Run it

You need [uv](https://docs.astral.sh/uv/) and 3 GB of free memory. The first four stages work without a GPU and without an API key. The
downloads are 1.8 GB for the dataset, 230 MB for two models and 300 MB of Python packages. On Linux the packages are 3.4 GB, because PyTorch
brings its NVIDIA libraries there.

```bash
git clone https://github.com/slavadubrov/search-ranking-stack.git
cd search-ranking-stack
uv sync
uv run download-data                   # writes a sample of 24 MB
uv run run-all --query "zenphone 6"    # follows one query, 10 to 20 seconds
uv run run-all                         # scores all 500 queries, 90 seconds
```

The times are from an Apple M5 Max. On its CPU alone, the last command takes 12 minutes. It replaces the files in `results/`. Add
`--out FOLDER` to keep them.

`--query` prints the rank of each product after each stage. These are the first lines, and `-` means "not among the 100 results":

```
  BM25  Dense  Hybrid  Cross-Enc.  Label       Product
     -      9      23           1  Exact       ASUS ZenFone 6 (ZS630KL-S855-6G64
     -      1       8           2  Complement  anccer Compatible for Asus Zenfon
    84      5       4           3  Complement  for Asus Zenfone 6 ZS630KL Premiu
     -      3      12           4  Substitute  ASUS ZenFone 5Z (ZS620KL-S845-6G6
     2      6       1           5  Complement  Asus Zenfone 6 Case, Asus Zenfone
```

You can search for any text. If it is not one of the 500 queries, the products have no labels.

## What each stage does

| Stage | What it reads | What it returns | Time, 500 queries |
| --- | --- | --- | --- |
| [BM25](src/search_ranking_stack/stages/s01_bm25.py) | the words of all 9,870 products | the best 100 | 3 s |
| [Embeddings](src/search_ranking_stack/stages/s02_dense.py) | one stored vector per product | the best 100 | 0.3 s, plus 6 s once |
| [Rank fusion](src/search_ranking_stack/stages/s03_hybrid_rrf.py) | only the ranks in the two lists | one list of 100 | 0.02 s |
| [Cross-encoder](src/search_ranking_stack/stages/s04_cross_encoder.py) | the query together with one product text, for 50 products | ranks 1 to 50 in a new order | 70 s |
| [LLM](src/search_ranking_stack/stages/s05_llm_rerank.py), optional | one prompt with the query and 10 products | ranks 1 to 10 in a new order | 7 min |

A product that neither BM25 nor the embeddings return cannot come back later. [docs/methods.md](docs/methods.md) explains each stage.

## Results

| Stage | NDCG@10 | MRR | Recall@100 |
| --- | --- | --- | --- |
| BM25 | 0.585 | 0.812 | 0.741 |
| Embeddings | 0.611 | 0.808 | 0.825 |
| Rank fusion | 0.628 | 0.834 | 0.842 |
| + Cross-encoder | 0.699 | 0.886 | 0.842 |
| + LLM, `llama3.2:3b` | 0.699 | 0.884 | 0.842 |

NDCG@10 is the main score: 1.0 means that the best products are at the top. The cross-encoder adds most. The small LLM adds nothing, and 67 of its
500 answers were not a complete ranking. The means do not show how many queries get worse:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/query-changes.dark.svg">
  <img alt="Change of NDCG@10 for each of the 500 queries. Rank fusion makes 257 queries better and 205 worse than embeddings alone. The cross-encoder makes 330 better and 128 worse. The LLM makes 147 better and 128 worse, with small changes." src="docs/diagrams/query-changes.svg" width="840">
</picture>

The table comes from [`results/metrics.json`](results/metrics.json), the figure from
[`results/per_query_ndcg.json`](results/per_query_ndcg.json), a second run in which 66 answers of the LLM were unusable.
[docs/metrics.md](docs/metrics.md) explains the scores.

## Add the LLM

```bash
ollama pull llama3.2:3b
uv run run-all --llm-mode ollama
```

| Mode | Model | Before the first run |
| --- | --- | --- |
| `ollama` | `llama3.2:3b`, 2 GB, or another model in `OLLAMA_MODEL` | install [Ollama](https://ollama.com/download) and load the model |
| `api` | Claude Haiku 5.5, less than $0.70 for 500 queries (calculated) | `uv sync --extra api`, then `ANTHROPIC_API_KEY` in `.env` |
| `local` | `Qwen/Qwen2.5-1.5B-Instruct`, a download of 3 GB | `uv sync --extra llm` |

[`.env.example`](.env.example) lists the settings. The option also works together with `--query`.

## Use your own products

Write three files with one JSON object per line. The grades go from 3 (exact) to 0 (irrelevant):

```
corpus.jsonl    {"product_id": "p1", "product_text": "ASUS ZenFone 6, 64 GB, black"}
queries.jsonl   {"query_id": "q1", "query": "zenphone 6"}
qrels.jsonl     {"query_id": "q1", "product_id": "p1", "relevance": 3}
```

```bash
uv run run-all --data my_shop --out my_results
```

The models and the numbers of products per stage are in [`config.py`](src/search_ranking_stack/config.py). To see the effect of a change,
compare `per_query_ndcg.json` from before and after.

## Limits

- The sample is small and comes from the train split of the dataset. Use it to compare stages, not to choose a model for your shop.
- A product without a label counts as wrong. This is the case for 34% of the first ten BM25 results and for 23% after the cross-encoder.
- BM25 splits the text only at spaces. With the pattern `\w+` it scores 0.620 instead of 0.585.
- Each query is compared with every product. That works for thousands of products, not for millions.
- The LLM reads the product texts as they are. A text that contains instructions can change the ranking.

## Development

`make check` runs Ruff, Pyrefly, Skylos and the tests, which use stand-ins for the models. `make help` lists all commands, and
`make notebook` opens a notebook that runs the stages one at a time.

[The stages](docs/methods.md) · [The scores](docs/metrics.md) · [The data](docs/dataset.md) · [MIT License](LICENSE)
