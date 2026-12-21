"""Index the policies: python -m rag.ingest"""

import hashlib

from rag.chunking import load_clauses
from rag.config import CHROMA_DIR, POLICIES_DIR
from rag.store import open_for_ingest


def ingest(embedder, policies_dir=POLICIES_DIR, chroma_dir=CHROMA_DIR):
    """Make the index match the policy files. Safe to run repeatedly.

    Only new or edited clauses are embedded. Superseded clauses are stored too,
    with their status; search filters them. Returns (clauses, embedded refs).
    """
    clauses = load_clauses(policies_dir)
    collection = open_for_ingest(embedder.model, chroma_dir)
    existing = collection.get(include=["metadatas"])
    old_hashes = {ref: metadata.get("text_hash")
                  for ref, metadata in zip(existing["ids"], existing["metadatas"])}

    changed, unchanged = [], []
    for clause in clauses:
        embed_text = embedder.model.format_document(clause.title, clause.text)
        text_hash = hashlib.sha256(embed_text.encode("utf-8")).hexdigest()
        metadata = {
            "policy_id": clause.policy_id,
            "clause_number": clause.clause_number,
            "title": clause.title,
            "status": clause.status,
            "effective_date": clause.effective_date,
            "text_hash": text_hash,
        }
        same = old_hashes.get(clause.clause_ref) == text_hash
        (unchanged if same else changed).append((clause, embed_text, metadata))

    # Free updates first, so that a failed API call cannot leave a superseded
    # clause marked active or a deleted clause searchable.
    if unchanged:
        collection.update(ids=[c.clause_ref for c, _, _ in unchanged],
                          metadatas=[metadata for _, _, metadata in unchanged])
    stale = sorted(old_hashes.keys() - {c.clause_ref for c in clauses})
    if stale:
        collection.delete(ids=stale)
    if changed:
        collection.upsert(
            ids=[c.clause_ref for c, _, _ in changed],
            embeddings=embedder.embed([text for _, text, _ in changed]),
            documents=[c.text for c, _, _ in changed],
            metadatas=[metadata for _, _, metadata in changed],
        )
    return clauses, [c.clause_ref for c, _, _ in changed]


def main():
    from rag.embeddings import GeminiEmbedder

    embedder = GeminiEmbedder()
    clauses, embedded = ingest(embedder)
    active = sum(c.status == "active" for c in clauses)
    print(f"{embedder.model.name} ({embedder.model.dimension}): {active} active and "
          f"{len(clauses) - active} superseded clauses indexed, {len(embedded)} embedded now")


if __name__ == "__main__":
    main()
