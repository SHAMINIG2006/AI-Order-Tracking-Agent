"""Small, file-backed Policy RAG module using Gemini embeddings and a JSON cache."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import tempfile
from pathlib import Path
from typing import Callable, Iterable

from dotenv import load_dotenv
try:
    from google import genai
except ImportError:  # Keeps offline retrieval/unit tests importable without the SDK.
    class _UnavailableGenAI:
        @staticmethod
        def Client(*args, **kwargs):
            raise RuntimeError("google-genai is not installed. Run: pip install -r requirements.txt")
    genai = _UnavailableGenAI()

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
POLICY_DIR = BASE_DIR / "policies"
CACHE_FILE = BASE_DIR / "embedding_cache.json"
EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")
MAX_WORDS = 300
# Conservative threshold. A score alone is never treated as proof that a policy exists.
MIN_SIMILARITY = float(os.getenv("POLICY_MIN_SIMILARITY", "0.48"))

_client = None


def get_client():
    """Create the Gemini client lazily, so importing this module never calls the API."""
    global _client
    if _client is None:
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is missing. Add it to your .env file.")
        _client = genai.Client(api_key=api_key)
    return _client


def chunk_text(text: str, max_words: int = MAX_WORDS) -> list[str]:
    """Split text into deterministic word-bounded chunks without losing content."""
    if isinstance(max_words, bool) or not isinstance(max_words, int) or max_words < 1:
        raise ValueError("max_words must be a positive integer.")
    words = str(text or "").split()
    return [" ".join(words[i:i + max_words]) for i in range(0, len(words), max_words)]


def get_chunk_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _cache_key(chunk_hash: str) -> str:
    return f"{EMBEDDING_MODEL}:{chunk_hash}"


def load_cache(cache_file: Path | None = None) -> dict:
    path = cache_file or CACHE_FILE
    if not path.exists():
        return {}
    try:
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        if not isinstance(data, dict):
            raise ValueError("Cache root must be a JSON object.")
        cleaned = {}
        for key, vector in data.items():
            if (isinstance(key, str) and isinstance(vector, list) and vector
                    and all(isinstance(x, (int, float)) and not isinstance(x, bool)
                            for x in vector)):
                cleaned[key] = [float(x) for x in vector]
        return cleaned
    except (json.JSONDecodeError, OSError, ValueError) as exc:
        raise RuntimeError(f"Cannot read embedding cache {path}: {exc}") from exc


def save_cache(cache: dict, cache_file: Path | None = None) -> None:
    """Atomically persist cache JSON to avoid corrupting it on interruption."""
    path = cache_file or CACHE_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=path.name, suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(cache, handle, ensure_ascii=False)
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.remove(temp_name)


def generate_embedding(text: str) -> list[float]:
    response = get_client().models.embed_content(model=EMBEDDING_MODEL, contents=text)
    embeddings = getattr(response, "embeddings", None) or []
    values = getattr(embeddings[0], "values", None) if embeddings else None
    if not values:
        raise RuntimeError("Embedding API returned no vector.")
    vector = [float(v) for v in values]
    if not all(__import__("math").isfinite(v) for v in vector):
        raise RuntimeError("Embedding API returned a non-finite vector.")
    return vector


def load_policy_chunks(policy_dir: Path | None = None) -> list[dict]:
    directory = policy_dir or POLICY_DIR
    if not directory.exists():
        raise FileNotFoundError(f"Policy directory does not exist: {directory}")
    files = sorted(directory.glob("*.txt"))
    if not files:
        raise FileNotFoundError(f"No .txt policy documents found in {directory}")
    chunks = []
    for path in files:
        content = path.read_text(encoding="utf-8-sig").strip()
        for index, chunk in enumerate(chunk_text(content), start=1):
            if chunk:
                chunks.append({
                    "source": path.name,
                    "chunk_id": f"{path.stem}_chunk_{index:03d}",
                    "text": chunk,
                    "hash": get_chunk_hash(chunk),
                })
    if not chunks:
        raise ValueError("Policy files are empty.")
    return chunks


def cosine_similarity(vector_a: Iterable[float], vector_b: Iterable[float]) -> float:
    """Pure-Python cosine similarity; NumPy is not required."""
    a, b = list(vector_a), list(vector_b)
    if len(a) != len(b):
        raise ValueError("Embedding dimensions do not match.")
    if not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = sum(x * x for x in a) ** 0.5
    norm_b = sum(y * y for y in b) ** 0.5
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


# Terms which commonly express the same customer-support concept. This coverage
# check helps avoid treating a merely related chunk (e.g. replacement) as proof
# of an undocumented warranty policy.
_SYNONYMS = {
    "refund": {"refund", "refunded", "moneyback", "money", "back", "reimbursement"},
    "return": {"return", "returns", "returned", "exchange"},
    "shipping": {"shipping", "shipment", "shipped", "delivery", "deliver", "courier", "dispatch"},
    "delivery": {"delivery", "deliver", "shipping", "shipment", "shipped"},
    "cancel": {"cancel", "cancellation", "cancelled", "canceled"},
    "replacement": {"replacement", "replace", "damaged", "defective"},
    "warranty": {"warranty", "guarantee"},
}
_STOP_WORDS = {"the", "a", "an", "is", "are", "am", "i", "we", "you", "my", "our", "your", "do", "does", "can", "could", "would", "what", "when", "where", "how", "many", "much", "for", "to", "of", "in", "on", "after", "before", "please", "tell", "me", "about", "will", "it", "be", "get", "have", "has", "this", "that", "within"}


def _coverage_terms(text: str) -> set[str]:
    tokens = set(re.findall(r"[a-z0-9]+", text.lower())) - _STOP_WORDS
    expanded = set(tokens)
    for token in tokens:
        expanded.update(_SYNONYMS.get(token, set()))
    # Normalize multi-word money-back wording through token overlap.
    return expanded


def _has_policy_coverage(query: str, chunk_text_value: str) -> bool:
    q_terms = _coverage_terms(query)
    d_terms = _coverage_terms(chunk_text_value)
    return bool(q_terms & d_terms)


def build_policy_index(*, policy_dir: Path | None = None,
                       cache_file: Path | None = None,
                       embedder: Callable[[str], list[float]] | None = None) -> tuple[list[dict], dict, dict]:
    """Embed only uncached policy chunks; return chunks, cache, and cache stats."""
    chunks = load_policy_chunks(policy_dir)
    cache = load_cache(cache_file)
    make_embedding = embedder or generate_embedding
    created = 0
    hits = 0
    for chunk in chunks:
        key = _cache_key(chunk["hash"])
        vector = cache.get(key)
        if vector is not None:
            hits += 1
            continue
        vector = make_embedding(chunk["text"])
        if not isinstance(vector, list) or not vector:
            raise RuntimeError("Embedder returned an empty or invalid vector.")
        cache[key] = [float(v) for v in vector]
        created += 1
    if created:
        save_cache(cache, cache_file)
    return chunks, cache, {"cache_hits": hits, "embeddings_created": created}


def search_policy_docs(query: str, top_k: int = 3, *,
                       policy_dir: Path | None = None,
                       cache_file: Path | None = None,
                       embedder: Callable[[str], list[float]] | None = None) -> dict:
    """Retrieve grounded policy chunks by cosine similarity with conservative coverage checks."""
    if not isinstance(query, str) or not query.strip():
        return {"status": "error", "message": "Search query cannot be empty.", "results": []}
    if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= 10:
        return {"status": "error", "message": "top_k must be an integer from 1 to 10.", "results": []}
    try:
        chunks, cache, stats = build_policy_index(
            policy_dir=policy_dir, cache_file=cache_file, embedder=embedder
        )
        query_vector = (embedder or generate_embedding)(query.strip())
        ranked = []
        for chunk in chunks:
            vector = cache[_cache_key(chunk["hash"])]
            score = cosine_similarity(query_vector, vector)
            if score >= MIN_SIMILARITY and _has_policy_coverage(query, chunk["text"]):
                ranked.append({
                    "source": chunk["source"],
                    "chunk_id": chunk["chunk_id"],
                    "text": chunk["text"],
                    "similarity": round(score, 4),
                })
        ranked.sort(key=lambda item: item["similarity"], reverse=True)
        results = ranked[:top_k]
        if not results:
            return {
                "status": "not_found", "query": query,
                "message": "No sufficiently relevant supporting policy was found. The policy cannot be confirmed.",
                "results": [], "cache": stats,
            }
        return {"status": "success", "query": query, "results": results, "cache": stats}
    except Exception as exc:
        logging.exception("Policy search failed")
        return {"status": "error", "query": query,
                "message": f"Policy retrieval failed: {type(exc).__name__}. Do not make policy claims.",
                "results": []}


if __name__ == "__main__":
    print(json.dumps(search_policy_docs("How long does a refund take?"), indent=2))
