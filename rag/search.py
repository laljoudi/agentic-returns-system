import chromadb

from rag.build_index import CHROMA_DIR, COLLECTION, embed


# Return the top_k active clauses closest in meaning to the query, best first.
def search_policy(query, top_k=5):
    collection = chromadb.PersistentClient(path=CHROMA_DIR).get_collection(COLLECTION)
    result = collection.query(
        # Gemini's documented format for a search query.
        query_embeddings=embed([f"task: search result | query: {query}"]),
        n_results=top_k,
        where={"status": "active"},  # superseded policies are never returned
    )

    clauses = []
    # Chroma returns one list per query. We sent one query, so we read list [0].
    for ref, text, metadata in zip(
        result["ids"][0], result["documents"][0], result["metadatas"][0]
    ):
        clauses.append({"clause_ref": ref, "text": text, **metadata})
    return clauses
