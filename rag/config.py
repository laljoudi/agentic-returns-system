"""All RAG settings."""

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
POLICIES_DIR = ROOT / "policies"
CHROMA_DIR = ROOT / "chroma_db"
EVAL_CASES_PATH = ROOT / "eval_cases.json"

DEFAULT_TOP_K = 5


@dataclass(frozen=True)
class EmbeddingModel:
    """A model, its output size, and how it expects texts to be written."""

    name: str
    dimension: int
    query_template: str = "{text}"
    document_template: str = "{title}: {text}"

    def format_query(self, text):
        return self.query_template.format(text=text)

    def format_document(self, title, text):
        return self.document_template.format(title=title, text=text)


# The one place to change the embedding model or dimension.
# gemini-embedding-2 has no task_type parameter: queries and documents are
# marked with the templates below. gemini-embedding-001 works differently, so
# check the docs before changing the name:
# https://ai.google.dev/gemini-api/docs/embeddings#task-types-embeddings-2
EMBEDDING_MODEL = EmbeddingModel(
    name="gemini-embedding-2",
    dimension=768,  # Google recommends 768, 1536 or 3072
    query_template="task: search result | query: {text}",
    document_template="title: {title} | text: {text}",
)


def collection_name(model):
    """One collection per model, dimension and templates; vectors never mix."""
    slug = re.sub(r"[^a-z0-9]+", "-", model.name.lower()).strip("-")
    identity = "\0".join((model.name, str(model.dimension),
                          model.query_template, model.document_template))
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:8]
    return f"policies-{slug}-{model.dimension}-{digest}"
