# The data

## Where it comes from

ESCI is a public dataset of Amazon Science, made for a competition at KDD 2022. For each search query, people judged a list of products.
Each product got one of four labels, and this repository gives each label a grade:

| Label | Grade | Meaning | Example for `zenphone 6` |
| --- | --- | --- | --- |
| Exact | 3 | fits all parts of the query | the ASUS ZenFone 6 |
| Substitute | 2 | can do the same job | the ASUS ZenFone 5Z |
| Complement | 1 | is used together with an exact product | a case for the ZenFone 6 |
| Irrelevant | 0 | does not fit | this query has none |

`download-data` reads [`tasksource/esci`](https://huggingface.co/datasets/tasksource/esci), a copy on Hugging Face that already
contains the product texts. The version is fixed in [`config.py`](../src/search_ranking_stack/config.py).

## The sample

- Only the train split and only English queries (`product_locale` is `us`).
- Only the reduced version of ESCI (`small_version` is 1). Its authors left out queries that they considered easy.
- 500 queries, drawn at random with seed 42.
- All products that were judged for these queries: 9,870 products and 9,984 labels, between 8 and 75 per query.
- 41.7% of the labels are Exact, 34.5% Substitute, 4.7% Complement and 19.0% Irrelevant.

The text of a product is its title, its brand, its bullet points and the first 500 characters of its description, joined with spaces.
The median text has 137 words.

## Files

`download-data` writes three files to `data/esci_sample/`, one JSON object per line. Your own data needs the same files. Fields in
brackets are optional.

| File | Fields |
| --- | --- |
| `corpus.jsonl` | `product_id`, `product_text`, [`product_title`], [`product_brand`], [`product_color`] |
| `queries.jsonl` | `query_id`, `query` |
| `qrels.jsonl` | `query_id`, `product_id`, `relevance` from 0 to 3 |

`run-all` adds `corpus_embeddings.npz`, the stored vectors. It writes the file again when the model or the products change.

## What to know before you trust a score

- **Many results have no label.** Each query searches all 9,870 products, but people judged only about 16 of them for it. A product
  without a label counts as wrong. This is the case for 34% of the first ten BM25 results and for 23% after the cross-encoder.
- **Some texts are not English.** `tasksource/esci` joins queries and products by product id only. About 1 in 100 products therefore has the
  Spanish or Japanese text of the same product.
- **It is not a held-out test set.** The queries come from the train split of ESCI, and models that you download may have seen them.

## License and citation

The dataset is published under the Apache 2.0 license at [amazon-science/esci-data](https://github.com/amazon-science/esci-data).

Reddy et al., [Shopping Queries Dataset: A Large-Scale ESCI Benchmark for Improving Product Search](https://arxiv.org/abs/2206.06588), 2022.
