from search_ranking_stack.data_loader import load_esci
from search_ranking_stack.stages import run_dense, s02_dense


def test_stored_vectors_are_used_only_for_the_same_products_and_model(monkeypatch, models, shop):
    data = load_esci(shop)
    first = run_dense(data)
    assert len(models.texts) == 4 + 2  # products and queries

    assert run_dense(data) == first
    assert len(models.texts) == 6 + 2  # only the queries

    data.corpus["p4"] = "Red phone"
    assert run_dense(data)["2"]["p4"] != first["2"]["p4"]
    assert len(models.texts) == 8 + 4 + 2

    monkeypatch.setattr(s02_dense, "BI_ENCODER_MODEL", "another/model")
    run_dense(data)
    assert len(models.texts) == 14 + 4 + 2
