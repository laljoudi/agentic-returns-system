from unittest.mock import MagicMock

from rag import build_index, search


# Superseded clauses are in the index, but search must never return them.
def test_superseded_clauses_are_never_returned(tmp_path, monkeypatch):
    # Fake embedding: every text gets the same vector, so only the filter decides.
    def fake_embed(texts):
        return [[1.0, 0.0] for text in texts]

    # Use a temporary database and no real API in both files.
    for module in (build_index, search):
        monkeypatch.setattr(module, "CHROMA_DIR", str(tmp_path))
        monkeypatch.setattr(module, "embed", fake_embed)

    build_index.build_index()
    refs = [clause["clause_ref"] for clause in search.search_policy("test", top_k=100)]

    assert "RET-001.1" in refs  # active
    assert "RET-009.1" not in refs  # superseded
    assert "RET-009.2" not in refs  # superseded


# Each text must be its own Content, or Gemini merges them into one vector.
def test_one_content_per_text(monkeypatch):
    fake_client = MagicMock()  # records how it was called, sends nothing
    monkeypatch.setattr(build_index.genai, "Client", fake_client)
    monkeypatch.setenv("GEMINI_API_KEY", "fake")

    build_index.embed(["one", "two"])

    contents = fake_client.return_value.models.embed_content.call_args.kwargs["contents"]
    assert [[part.text for part in content.parts] for content in contents] == [["one"], ["two"]]
