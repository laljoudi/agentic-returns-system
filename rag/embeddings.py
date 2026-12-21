"""Turn text into vectors with the Gemini API.

Any object with a `model` (EmbeddingModel) and an `embed(texts)` method can be
used as an embedder; the tests use a fake one. Texts must already be formatted
with model.format_query or model.format_document.
"""

from google import genai
from google.genai import types

from rag.config import EMBEDDING_MODEL
from settings import gemini_api_key

BATCH_SIZE = 100  # most texts the API accepts in one request

# Free-tier limits are per minute, so the waits (about 2, 4, 8, 16, 32 and 60
# seconds) add up to more than a minute before giving up.
RETRY = types.HttpRetryOptions(
    attempts=7, initial_delay=2, exp_base=2, max_delay=60,
    http_status_codes=[408, 429, 500, 502, 503, 504],
)


class GeminiEmbedder:
    def __init__(self, model=EMBEDDING_MODEL, api_key=None, base_url=None):
        self.model = model
        self._client = genai.Client(
            api_key=api_key or gemini_api_key(),
            http_options=types.HttpOptions(
                base_url=base_url, timeout=30_000, retry_options=RETRY),
        )

    def embed(self, texts):
        vectors = []
        for start in range(0, len(texts), BATCH_SIZE):
            batch = texts[start:start + BATCH_SIZE]
            response = self._client.models.embed_content(
                model=self.model.name,
                # One Content per text. A plain list of strings would be merged
                # into a single vector by gemini-embedding-2.
                contents=[types.Content(parts=[types.Part(text=t)]) for t in batch],
                config=types.EmbedContentConfig(output_dimensionality=self.model.dimension),
            )
            new = [embedding.values for embedding in response.embeddings or []]
            if len(new) != len(batch) or any(len(v) != self.model.dimension for v in new):
                raise RuntimeError("Gemini returned an unexpected number or size of vectors")
            vectors.extend(new)
        return vectors
