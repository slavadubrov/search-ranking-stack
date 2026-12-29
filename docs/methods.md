# The five stages

Each stage is one function in one file. It returns `{query_id: {product_id: score}}`, so you can read, run or replace each stage alone. The
settings are in [`config.py`](../src/search_ranking_stack/config.py).

## 1. BM25

[`s01_bm25.py`](../src/search_ranking_stack/stages/s01_bm25.py), with [`rank_bm25`](https://github.com/dorianbrown/rank_bm25)

BM25 adds up one value for each query word that the product text contains. A rare word counts more than a common one. Each repeat of a word
adds less than the one before, and a long text gets no advantage from its length.

```
score = sum over the query words of
        idf(word) × count × (k1 + 1) / (count + k1 × (1 - b + b × length / mean length))
```

`rank_bm25` uses k1 = 1.5 and b = 0.75.

`tokenize` makes the text lower case and splits it at spaces. `headphones,` and `headphones` are therefore two different words. BM25 finds only
exact words: `zenphone` is in no product, so the query `zenphone 6` becomes a search for `6`.

## 2. Embeddings

[`s02_dense.py`](../src/search_ranking_stack/stages/s02_dense.py), with
[`all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)

The model turns each text into a vector of 384 numbers. Texts with a similar meaning get similar vectors, so `zenphone` is close to `ZenFone`.
The vectors of the products do not depend on the query. They are computed once and stored next to the data in `corpus_embeddings.npz`.

The model reads the first 256 word pieces of a text and ignores the rest without a message.

## 3. Rank fusion

[`s03_hybrid_rrf.py`](../src/search_ranking_stack/stages/s03_hybrid_rrf.py), after
[Cormack et al. 2009](https://cormack.uwaterloo.ca/cormacksigir09-rrf.pdf)

BM25 scores and cosine similarities have different scales, so you cannot add them. Reciprocal rank fusion (RRF) uses only the ranks. A product
gets 1 / (60 + rank) from each list that contains it. For `zenphone 6`:

| Product | BM25 | Embeddings | Sum | New rank |
| --- | --- | --- | --- | --- |
| A case for the phone | 2 | 6 | 1/62 + 1/66 = 0.0313 | 1 |
| The phone | not found | 9 | 1/69 = 0.0145 | 23 |

With the constant 60, a product at rank 50 in both lists (0.0182) comes before a product at rank 1 in one list (0.0164). A smaller constant
(`RRF_K`) gives the first ranks more weight.

## 4. Cross-encoder

[`s04_cross_encoder.py`](../src/search_ranking_stack/stages/s04_cross_encoder.py), with
[`ms-marco-MiniLM-L12-v2`](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L12-v2)

The model reads the query and one product text together and returns one score for the pair. It can therefore see that `6` in the query belongs to
the phone and does not mean a pack of six folders. Nothing can be stored: each new query needs 50 new pairs. For this reason, the stage scores
only the first 50 products (`TOP_K_RERANK_CE`). It cuts each text to 2,048 characters, and the model reads at most 512 word pieces per pair.

The products from rank 51 to 100 stay behind the scored ones, in their old order. The scores of the model can be negative, and RRF scores are always
positive. If you sorted both together, a product without a score could land above a scored one. `merge_head_and_tail` therefore gives every
product a new score from its place: 100, 99, … 1.

## 5. LLM

[`s05_llm_rerank.py`](../src/search_ranking_stack/stages/s05_llm_rerank.py), after [RankGPT](https://arxiv.org/abs/2304.09542)

One prompt contains the query and the first 10 products (`TOP_K_RERANK_LLM`), cut to 200 words each. The model answers with an order:

```
[1], [3], [4], [6], [8], [9], [10], [2], [5], [7]
```

The answer counts only if it names each of the ten numbers exactly once. If a number is missing, repeated or unknown, or if the request fails,
the query keeps the order of the cross-encoder. `run-all` prints how often this happens and writes it as `fallback_rate` to `metrics.json`.

An answer has at most 100 tokens. Ollama and Claude get 60 seconds per request. Before the first stage, `run-all` sends one short request, so
that a missing model or a wrong key stops the run at once.
