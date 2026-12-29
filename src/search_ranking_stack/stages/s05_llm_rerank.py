"""
Stage 3: LLM

Asks an LLM to order the first 10 products of the cross-encoder (inspired by RankGPT). An answer
counts only if it names every product exactly once. Otherwise the cross-encoder order stays for
that query, and the query counts as a fallback.

Three modes (`--llm-mode`):
- ollama: a model in Ollama on this computer
- api: Claude, needs `uv sync --extra api` and ANTHROPIC_API_KEY
- local: a Hugging Face model in this process, needs `uv sync --extra llm`

Article: https://slavadubrov.com/blog/2026/02/08/search-ranking-stack/#the-listwise-prompt
"""

import re
import time
from collections.abc import Callable
from functools import cache

from rich.console import Console
from tqdm import tqdm

from ..config import (
    LLM_MODEL_API,
    LLM_MODEL_LOCAL,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    REVISIONS,
    TOP_K_RERANK_LLM,
    TOP_K_RETRIEVAL,
)
from ..data_loader import ESCIData, Ranking
from .s04_cross_encoder import rank_scores, sorted_candidates

console = Console()


def _create_listwise_prompt(
    query: str, documents: list[tuple[str, str]], max_words: int = 200
) -> str:
    """Create a listwise ranking prompt inspired by RankGPT."""
    n = len(documents)

    doc_texts = []
    for i, (_doc_id, doc_text) in enumerate(documents, start=1):
        words = doc_text.split()[:max_words]
        doc_texts.append(f"[{i}] {' '.join(words)}")

    docs_formatted = "\n\n".join(doc_texts)

    return (
        f"I will provide you with {n} product listings, each indicated by a numerical "
        f"identifier [1] to [{n}]. Rank the products based on their relevance to the "
        f'search query: "{query}"\n\n'
        "Consider:\n"
        "- Exact matches (product satisfies all query requirements) should rank highest\n"
        "- Substitutes (functional alternatives) should rank above complements\n"
        "- Completely irrelevant products should rank lowest\n\n"
        f"{docs_formatted}\n\n"
        "Rank the products from most relevant to least relevant.\n"
        "Output ONLY a comma-separated list of product identifiers, e.g.: [3], [1], [2], ...\n"
        "Do not explain your reasoning. Only output the ranking."
    )


def _parse_ranking(output: str, n: int) -> list[int] | None:
    """Return 0-based positions if the output ranks IDs 1..n exactly once."""
    positions = [int(m) - 1 for m in re.findall(r"\[(\d+)\]", output)]

    # Reject missing, duplicate, and out-of-range IDs.
    if sorted(positions) != list(range(n)):
        return None

    return positions


def _rerank(
    data: ESCIData,
    ce_results: Ranking,
    generate: Callable[[str], str],
    top_k_rerank: int,
    top_k_output: int,
) -> tuple[Ranking, int]:
    """Send one prompt per query.

    Returns:
        ({query_id: {doc_id: rank_score}}, number of queries that kept the cross-encoder order)
    """
    reranked_results: Ranking = {}
    fallbacks = 0
    start = time.time()

    for query_id, query_text in tqdm(data.queries.items(), desc="  Queries", leave=False):
        original = sorted_candidates(ce_results[query_id], top_k_output)
        ce_ids = [doc_id for doc_id, _ in original]
        head = ce_ids[:top_k_rerank]
        documents = [(doc_id, data.corpus.get(doc_id, "")) for doc_id in head]

        try:
            ranking = _parse_ranking(
                generate(_create_listwise_prompt(query_text, documents)), len(head)
            )
        except Exception as e:  # network or backend error: count it as a fallback
            console.print(f"    [yellow]LLM error for query {query_id}: {e}[/yellow]")
            ranking = None

        if ranking is None:
            fallbacks += 1
            ordered = ce_ids  # keep the entire cross-encoder order
        else:
            ordered = [head[i] for i in ranking] + ce_ids[top_k_rerank:]

        reranked_results[query_id] = rank_scores(ordered)

    console.print(
        f"  Queries: {len(reranked_results):,}, unusable answers: {fallbacks:,}, "
        f"{time.time() - start:.1f}s"
    )
    return reranked_results, fallbacks


def _local_generate() -> Callable[[str], str]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    revision = REVISIONS.get(LLM_MODEL_LOCAL)
    tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL_LOCAL, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(
        LLM_MODEL_LOCAL, revision=revision, dtype="auto", device_map="auto"
    )

    def generate(prompt: str) -> str:
        messages = [{"role": "user", "content": prompt}]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(text, return_tensors="pt").to(model.device)
        outputs = model.generate(
            **inputs, max_new_tokens=100, do_sample=False, pad_token_id=tokenizer.eos_token_id
        )
        return tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True
        )

    return generate


def _api_generate() -> Callable[[str], str]:
    import anthropic

    client = anthropic.Anthropic(timeout=60.0)

    def generate(prompt: str) -> str:
        response = client.messages.create(
            model=LLM_MODEL_API,
            max_tokens=2000,  # the model thinks before it answers, and this counts too
            output_config={"effort": "low"},
            messages=[{"role": "user", "content": prompt}],
        )
        # A refused request has no text. It then counts as an unusable answer.
        return "".join(block.text for block in response.content if block.type == "text")

    return generate


def _ollama_generate() -> Callable[[str], str]:
    import httpx

    def generate(prompt: str) -> str:
        response = httpx.post(
            f"{OLLAMA_BASE_URL}/api/generate",
            json={
                "model": OLLAMA_MODEL,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": 0.0, "num_predict": 100},
            },
            timeout=60.0,
        )
        if response.is_error:
            raise RuntimeError(response.text)  # for example: the model is not installed
        return response.json()["response"]

    return generate


# mode: (model, function that prepares it, what to check when it does not answer)
BACKENDS = {
    "ollama": (
        OLLAMA_MODEL,
        _ollama_generate,
        f"Start Ollama at {OLLAMA_BASE_URL} and run: ollama pull {OLLAMA_MODEL}",
    ),
    "api": (
        LLM_MODEL_API,
        _api_generate,
        "Run: uv sync --extra api, and set ANTHROPIC_API_KEY in .env",
    ),
    "local": (LLM_MODEL_LOCAL, _local_generate, "Run: uv sync --extra llm"),
}


@cache
def connect(mode: str) -> Callable[[str], str]:
    """Prepare the LLM of a mode and return a function that sends it a prompt.

    One short request comes first. Without it, a wrong key would only show up as an unusable answer
    for every query, at the end of the run.
    """
    if mode not in BACKENDS:
        raise ValueError(f"Unknown LLM mode: {mode}. Valid modes: {', '.join(BACKENDS)}")

    model_name, make_generate, advice = BACKENDS[mode]
    try:
        generate = make_generate()
        generate("Answer with [1].")
    except Exception as error:
        raise RuntimeError(f"{model_name} does not answer: {error}\n{advice}") from error
    return generate


def run_llm_rerank(
    data: ESCIData,
    ce_results: Ranking,
    mode: str,
    top_k_rerank: int = TOP_K_RERANK_LLM,
    top_k_output: int = TOP_K_RETRIEVAL,
) -> tuple[Ranking, int]:
    """Let an LLM put the first `top_k_rerank` products of each query in a new order.

    Returns:
        ({query_id: {doc_id: rank_score}}, number of queries that kept the cross-encoder order)
    """
    generate = connect(mode)
    console.print(f"\n[bold cyan]Stage 3: LLM ({BACKENDS[mode][0]})[/bold cyan]")
    return _rerank(data, ce_results, generate, top_k_rerank, top_k_output)
