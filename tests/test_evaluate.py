from search_ranking_stack.evaluate import evaluate


def test_missing_query_counts_as_zero():
    qrels = {"a": {"doc": 1}, "b": {"doc": 1}}
    assert evaluate(qrels, {"a": {"doc": 1.0}}, {"recip_rank"}) == {"recip_rank": 0.5}
