from __future__ import annotations

import logging
from collections.abc import Callable
from contextlib import contextmanager
from contextvars import ContextVar

from langchain_google_genai import GoogleGenerativeAIEmbeddings

from app import db
from app.ai.quota import run_with_quota_guard
from app.config import settings, strip_google_prefix

logger = logging.getLogger(__name__)

EmbedFn = Callable[[str], list[float]]
_embed_override: ContextVar[EmbedFn | None] = ContextVar("rag_embed_override", default=None)


def _get_embeddings_client() -> GoogleGenerativeAIEmbeddings:
    if not settings.google_api_key:
        raise RuntimeError("GOOGLE_API_KEY is not configured for Gemini embeddings.")
    model_id = strip_google_prefix(settings.embedding_model)
    return GoogleGenerativeAIEmbeddings(
        model=f"models/{model_id}" if not model_id.startswith("models/") else model_id,
        google_api_key=settings.google_api_key,
        output_dimensionality=settings.embedding_dimensions,
    )


@contextmanager
def override_embeddings(fn: EmbedFn):
    """Temporarily override the embedding function (used in offline tests and evals)."""
    token = _embed_override.set(fn)
    try:
        yield
    finally:
        _embed_override.reset(token)


def embed_text(text: str) -> list[float]:
    """Generate a dense embedding vector for text using Gemini free-tier embeddings."""
    override = _embed_override.get()
    if override is not None:
        return override(text)

    client = _get_embeddings_client()
    return run_with_quota_guard(
        lambda: client.embed_query(text, output_dimensionality=settings.embedding_dimensions)
    )


def retrieve_relevant_entries(query: str, top_k: int = 4) -> list[dict]:
    """Retrieve the top-k semantically matching knowledge base entries via pgvector."""
    if not query.strip():
        return []
    query_embedding = embed_text(query)
    return db.search_knowledge_base(query_embedding, limit=top_k)


def format_rag_context(entries: list[dict]) -> str:
    """Format retrieved knowledge base entries into prompt-ready RAG context."""
    if not entries:
        return ""
    blocks = []
    for entry in entries:
        similarity = entry.get("similarity")
        score_str = f" (similarity: {similarity:.2f})" if isinstance(similarity, (int, float)) else ""
        blocks.append(
            f"[{entry.get('section', 'unknown')} / {entry.get('title', 'untitled')}{score_str}]\n"
            f"{entry.get('content', '')}"
        )
    return "\n\n".join(blocks)
