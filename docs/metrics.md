# The scores

[`evaluate.py`](../src/search_ranking_stack/evaluate.py) computes three scores with
[`pytrec_eval`](https://github.com/cvangysel/pytrec_eval) and takes the mean over all queries. A query without results counts as 0.

## NDCG@10

NDCG@10 is the main score. It asks: are the best products at the top of the first ten?

```
DCG@10  = grade₁ / log₂(2) + grade₂ / log₂(3) + … + grade₁₀ / log₂(11)
NDCG@10 = DCG@10 / DCG@10 of the best possible order
```

An example with three products, one Exact (3), one Substitute (2) and one Complement (1):

| Rank | Divide by | This order | | Best order | |
| --- | --- | --- | --- | --- | --- |
| 1 | 1.000 | Substitute | 2.000 | Exact | 3.000 |
| 2 | 1.585 | Exact | 1.893 | Substitute | 1.262 |
| 3 | 2.000 | Complement | 0.500 | Complement | 0.500 |
| Sum | | | 4.393 | | 4.762 |

NDCG = 4.393 / 4.762 = 0.9225.

This is the version with the plain grade, as in `trec_eval`. Other tools use 2^grade - 1 and get 0.843 for the same list. The ESCI paper also
uses other grades (1, 0.1, 0.01 and 0). Compare only scores that use the same formula and the same grades.

## MRR

1 divided by the rank of the first product with a grade above 0, among up to 100 results. Rank 1 gives 1.0 and rank 3 gives 0.33. A
Complement counts here, too: a phone case at rank 1 gives 1.0 for a search for the phone.

## Recall@100

The share of the products with a grade above 0 that are among the 100 results. The cross-encoder and the LLM only change the order of these
100 products, so this score stays the same after rank fusion.

## Better and worse queries

The mean can rise while many queries get worse. `run-all` therefore also counts the queries whose NDCG@10 rose, stayed and fell with each step. The
score of each query is in `per_query_ndcg.json`:

```python
import pandas as pd

scores = pd.read_json("results/per_query_ndcg.json", orient="index")
change = scores["+ Cross-Encoder"] - scores["Hybrid (RRF)"]
print(change.sort_values().head())  # the five queries that lost the most
```

## Wrong order or missing products?

A low NDCG@10 can have two causes: the product is not among the 100 results, or it is there but too far down. The article has a function that
separates the two: [Candidates or order?](https://slavadubrov.com/blog/2026/02/08/search-ranking-stack/#candidates-or-order)
