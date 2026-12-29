"""Settings: paths, models, and how many products each stage reads."""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# --- Paths ---
PROJECT_ROOT = Path(__file__).resolve().parents[2]
ESCI_DIR = PROJECT_ROOT / "data" / "esci_sample"
RESULTS_DIR = PROJECT_ROOT / "results"

# --- ESCI dataset ---
ESCI_HF_DATASET = "tasksource/esci"
ESCI_LOCALE = "us"
ESCI_TARGET_QUERIES = 500
ESCI_SEED = 42
ESCI_LABEL_MAP = {"Exact": 3, "Substitute": 2, "Complement": 1, "Irrelevant": 0}

# --- Models ---
BI_ENCODER_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L12-v2"
LLM_MODEL_LOCAL = "Qwen/Qwen2.5-1.5B-Instruct"
LLM_MODEL_API = "claude-haiku-4-5-20251001"

OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:3b")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

# The Git commit of each download on Hugging Face, so that a later upload cannot change the results.
# A model that is not in this list is loaded in its newest version.
REVISIONS = {
    "tasksource/esci": "8113b17a5d4099e20243282c926f1bc1a08a4d13",
    "sentence-transformers/all-MiniLM-L6-v2": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
    "cross-encoder/ms-marco-MiniLM-L12-v2": "7b0235231ca2674cb8ca8f022859a6eba2b1c968",
    "Qwen/Qwen2.5-1.5B-Instruct": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
}

# --- How many products each stage reads ---
TOP_K_RETRIEVAL = 100  # BM25, embeddings and fusion return this many per query
TOP_K_RERANK_CE = 50  # the cross-encoder puts this many in a new order
TOP_K_RERANK_LLM = 10  # the LLM puts this many in a new order
RRF_K = 60  # constant of reciprocal rank fusion (Cormack et al. 2009)

# --- Scores ---
EVAL_METRICS = {"ndcg_cut_10", "recip_rank", "recall_100"}
