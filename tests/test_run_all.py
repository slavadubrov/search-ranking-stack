"""Run the command with stand-ins for the models."""

import json
import sys

import pytest

from search_ranking_stack import run_all
from search_ranking_stack.stages import s05_llm_rerank


def run(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["run-all", *map(str, args)])
    run_all.main()


def test_writes_all_files_to_the_chosen_folder(monkeypatch, models, shop, tmp_path, capsys):
    out = tmp_path / "out"
    run(monkeypatch, "--data", shop, "--out", out)
    assert sorted(path.name for path in out.iterdir()) == [
        "label_distribution.png",
        "metrics.json",
        "metrics_comparison.png",
        "per_query_ndcg.json",
    ]
    metrics = json.loads((out / "metrics.json").read_text())
    assert list(metrics) == ["BM25", "Dense Bi-Encoder", "Hybrid (RRF)", "+ Cross-Encoder"]
    assert metrics["+ Cross-Encoder"]["ndcg_cut_10"] == 1.0
    per_query = json.loads((out / "per_query_ndcg.json").read_text())
    assert per_query["1"]["+ Cross-Encoder"] == 1.0
    assert "Queries whose NDCG@10 changed" in capsys.readouterr().out


def test_follows_one_query(monkeypatch, models, shop, tmp_path, capsys):
    out = tmp_path / "out"
    run(monkeypatch, "--data", shop, "--out", out, "--query", "Zenfone 6 phone")
    result = json.loads((out / "example_zenfone_6_phone.json").read_text())
    first = result["products"][0]
    assert (first["product_id"], first["label"]) == ("p1", "Exact")
    assert first["ranks"]["+ Cross-Encoder"] == 1
    assert "NDCG@10" in capsys.readouterr().out


def test_follows_a_query_without_labels_and_writes_no_file(
    monkeypatch, models, shop, tmp_path, capsys
):
    results = tmp_path / "results"
    monkeypatch.setattr(run_all, "RESULTS_DIR", results)
    run(monkeypatch, "--data", shop, "--query", "red phone")
    output = capsys.readouterr().out
    assert "Not judged  Red folder" in output and "NDCG@10" not in output
    assert not results.exists()


def test_missing_data_names_the_command(monkeypatch, tmp_path):
    with pytest.raises(SystemExit, match="Run: uv run download-data"):
        run(monkeypatch, "--data", tmp_path)


def test_llm_answers_change_the_order(monkeypatch, models, shop, ollama, tmp_path):
    test_request = (200, {"response": "[1]"})
    ollama.replies = [
        test_request,
        (200, {"response": "[2], [1], [3], [4]"}),
        (200, {"response": "[1], [1]"}),
    ]
    run(monkeypatch, "--data", shop, "--out", tmp_path, "--llm-mode", "ollama")
    metrics = json.loads((tmp_path / "metrics.json").read_text())
    per_query = json.loads((tmp_path / "per_query_ndcg.json").read_text())
    assert metrics["+ LLM Reranker"]["fallback_rate"] == 0.5  # the second answer names [1] twice
    assert per_query["1"]["+ LLM Reranker"] < per_query["1"]["+ Cross-Encoder"]
    assert per_query["2"]["+ LLM Reranker"] == per_query["2"]["+ Cross-Encoder"]
    assert len(ollama.prompts) == 3


def test_missing_ollama_model_stops_before_the_stages(monkeypatch, models, shop, ollama):
    ollama.replies = [(404, {"error": "model 'llama3.2:3b' not found"})]
    with pytest.raises(SystemExit, match="not found.*\n.*ollama pull"):
        run(monkeypatch, "--data", shop, "--llm-mode", "ollama")
    assert models.texts == []


def test_ollama_that_does_not_run_stops_before_the_stages(monkeypatch, models, shop):
    monkeypatch.setattr(s05_llm_rerank, "OLLAMA_BASE_URL", "http://127.0.0.1:9")
    with pytest.raises(SystemExit, match="does not answer.*\nStart Ollama"):
        run(monkeypatch, "--data", shop, "--llm-mode", "ollama")
    assert models.texts == []
