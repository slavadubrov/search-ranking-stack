import pytest

from search_ranking_stack.evaluate import analyze_label_ranking, count_changes, evaluate


def test_missing_query_counts_as_zero():
    qrels = {"a": {"doc": 1}, "b": {"doc": 1}}
    assert evaluate(qrels, {"a": {"doc": 1.0}}, {"recip_rank"}) == {"recip_rank": 0.5}


def test_ndcg_uses_the_plain_grade():
    """docs/metrics.md shows this example. With the gain 2^grade - 1 it would be 0.843."""
    qrels = {"q": {"exact": 3, "substitute": 2, "complement": 1}}
    results = {"q": {"substitute": 3.0, "exact": 2.0, "complement": 1.0}}
    assert evaluate(qrels, results)["ndcg_cut_10"] == pytest.approx(0.9225, abs=1e-4)


def test_product_without_a_label_is_not_called_irrelevant():
    shares = analyze_label_ranking({"q": {"a": 3, "b": 0}}, {"q": {"a": 3, "b": 2, "c": 1, "d": 0}})
    assert shares == {
        "Exact": 0.25,
        "Substitute": 0,
        "Complement": 0,
        "Irrelevant": 0.25,
        "Not judged": 0.5,
    }


def test_count_changes():
    before = {"a": 0.5, "b": 0.5, "c": 0.5, "d": 0.1}
    assert count_changes(before, {"a": 0.6, "b": 0.5, "c": 0.4, "d": 0.2}) == (2, 1, 1)
