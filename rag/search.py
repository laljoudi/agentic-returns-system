"""Find the active policy clauses most relevant to a query."""

from functools import lru_cache

from rag.config import CHROMA_DIR, DEFAULT_TOP_K
from rag.store import open_for_search


@lru_cache(maxsize=1)
def default_embedder():
    from rag.embeddings import GeminiEmbedder

    return GeminiEmbedder()


def search_policy(query, top_k=DEFAULT_TOP_K, *, embedder=None, chroma_dir=CHROMA_DIR):
    """Return up to top_k active clauses, best match first.

    Superseded clauses are excluded inside the database query, so they can
    neither be returned nor use up one of the top_k places.
    """
    if not query or not query.strip():
        raise ValueError("query must not be empty")
    if top_k < 1:
        raise ValueError("top_k must be at least 1")

    embedder = embedder or default_embedder()
    formatted = embedder.model.format_query(query)
    result = open_for_search(embedder.model, chroma_dir).query(
        query_embeddings=embedder.embed([formatted]),
        n_results=top_k,
        where={"status": "active"},
        include=["documents", "metadatas", "distances"],
    )
    return [
        {
            "clause_ref": ref,
            "text": text,
            "policy_id": metadata["policy_id"],
            "clause_number": metadata["clause_number"],
            "title": metadata["title"],
            "status": metadata["status"],
            "effective_date": metadata["effective_date"],
            "score": round(1 - distance, 4),
        }
        for ref, text, metadata, distance in zip(
            result["ids"][0], result["documents"][0],
            result["metadatas"][0], result["distances"][0],
        )
    ]
