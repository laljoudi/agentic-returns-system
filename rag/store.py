"""ChromaDB access: one persistent collection per embedding model."""

import chromadb
from chromadb.config import Settings
from chromadb.errors import NotFoundError

from rag.config import CHROMA_DIR, collection_name


def _client(chroma_dir):
    return chromadb.PersistentClient(
        path=str(chroma_dir), settings=Settings(anonymized_telemetry=False)
    )


# embedding_function=None: vectors always come from our own embedder, so Chroma
# never downloads its default model.
def open_for_ingest(model, chroma_dir=CHROMA_DIR):
    return _client(chroma_dir).get_or_create_collection(
        collection_name(model),
        embedding_function=None,
        configuration={"hnsw": {"space": "cosine"}},
        metadata={"embedding_model": model.name, "dimension": model.dimension},
    )


def open_for_search(model, chroma_dir=CHROMA_DIR):
    try:
        return _client(chroma_dir).get_collection(
            collection_name(model), embedding_function=None
        )
    except NotFoundError as error:
        raise RuntimeError(
            f"No index for {model.name}. Run `python -m rag.ingest` first."
        ) from error
