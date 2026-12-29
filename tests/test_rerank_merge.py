import sys
from types import SimpleNamespace

from search_ranking_stack.stages.s03_hybrid_rrf import reciprocal_rank_fusion
from search_ranking_stack.stages.s04_cross_encoder import merge_head_and_tail
from search_ranking_stack.stages.s05_llm_rerank import (
    _api_generate,
    _create_listwise_prompt,
    _parse_ranking,
)


def test_fusion_prefers_a_product_in_both_lists():
    """The first figure of the README: a case at 2 and 6 comes before a phone at 9 in one list."""
    bm25 = {"q": {"folders": 9.0, "case": 8.0}}
    dense = {"q": {**{f"d{i}": 1 - i / 10 for i in range(5)}, "case": 0.4, "x": 0.3, "y": 0.2}}
    dense["q"]["phone"] = 0.1
    scores = reciprocal_rank_fusion([bm25, dense])["q"]
    assert scores["case"] == 1 / 62 + 1 / 66
    assert scores["phone"] == 1 / 69
    assert list(scores)[0] == "case" and list(scores)[-1] == "phone"


def test_negative_head_scores_stay_above_unscored_tail():
    original = [("a", 0.03), ("b", 0.02), ("c", 0.016), ("d", 0.01)]
    scores = merge_head_and_tail(original, [("a", -3.2), ("b", 4.1)])
    assert sorted(scores, key=lambda doc_id: -scores[doc_id]) == ["b", "a", "c", "d"]


def test_parser_rejects_missing_duplicate_and_out_of_range_ids():
    assert _parse_ranking("[2], [1], [3]", 3) == [1, 0, 2]
    assert _parse_ranking("[2], [1]", 3) is None
    assert _parse_ranking("[2], [2], [1]", 3) is None
    assert _parse_ranking("[2], [1], [4]", 3) is None
    assert _parse_ranking("no ranking", 3) is None


def test_claude_answer_can_start_with_a_thinking_block(monkeypatch):
    thinking, text = SimpleNamespace(type="thinking"), SimpleNamespace(type="text", text="[2], [1]")
    replies = [[thinking, text], []]  # the second one is a refused request

    class Client:
        def __init__(self, **_):
            self.messages = self

        def create(self, **_):
            return SimpleNamespace(content=replies.pop(0))

    monkeypatch.setitem(sys.modules, "anthropic", SimpleNamespace(Anthropic=Client))
    generate = _api_generate()
    assert _parse_ranking(generate("..."), 2) == [1, 0]
    assert _parse_ranking(generate("..."), 2) is None


def test_prompt_is_the_one_in_the_article():
    """The committed LLM results come from this text, and the article quotes it."""
    prompt = _create_listwise_prompt("wireless headphones", [("a", "Sony " * 300), ("b", "Case")])
    assert (
        prompt
        == f"""\
I will provide you with 2 product listings, each indicated by a numerical identifier [1] to [2]. \
Rank the products based on their relevance to the search query: "wireless headphones"

Consider:
- Exact matches (product satisfies all query requirements) should rank highest
- Substitutes (functional alternatives) should rank above complements
- Completely irrelevant products should rank lowest

[1] {"Sony " * 199}Sony

[2] Case

Rank the products from most relevant to least relevant.
Output ONLY a comma-separated list of product identifiers, e.g.: [3], [1], [2], ...
Do not explain your reasoning. Only output the ranking."""
    )
