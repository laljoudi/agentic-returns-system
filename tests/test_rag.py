"""RAG tests. They use a fake embedder and never call the real API."""

import re
import shutil
import sys
import tempfile
import unittest
import zlib
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rag.chunking import chunk_policy, load_clauses
from rag.config import EMBEDDING_MODEL, POLICIES_DIR, EmbeddingModel, collection_name
from rag.evaluate import evaluate, load_cases, misses
from rag.ingest import ingest
from rag.search import search_policy
from rag.store import open_for_search


class FakeEmbedder:
    """Deterministic bag of words: shared words give similar vectors."""

    def __init__(self, name="fake/model"):
        self.model = EmbeddingModel(name, 512)
        self.embedded = []  # every text it was asked to embed

    def _vector(self, text):
        vector = [0.0] * 512
        vector[0] = 0.01  # never an all-zero vector
        for word in re.findall(r"\w+", text):
            vector[zlib.crc32(word.encode("utf-8")) % 512] += 1.0
        return vector

    def embed(self, texts):
        self.embedded += texts
        return [self._vector(text) for text in texts]


class ChunkingTest(unittest.TestCase):
    def test_every_clause_line_becomes_one_chunk(self):
        expected = []
        for path in POLICIES_DIR.glob("*.md"):
            expected += re.findall(r"^(RET-\d+\.\d+)", path.read_text(encoding="utf-8"), re.M)
        self.assertCountEqual([c.clause_ref for c in load_clauses()], expected)

    def test_metadata_is_kept(self):
        clause = {c.clause_ref: c for c in load_clauses()}["RET-009.1"]
        self.assertEqual(
            (clause.policy_id, clause.clause_number, clause.status, clause.effective_date),
            ("RET-009", 1, "superseded", "2025-01-01"))
        self.assertNotIn("RET-009.1", clause.text)

    def test_malformed_policies_are_refused(self):
        good = (POLICIES_DIR / "01-return-window.md").read_text(encoding="utf-8")
        self.assertEqual(len(chunk_policy(good)), 3)
        for old, new in [
            ("status: active\n", ""),
            ("status: active", "status: draft"),
            ("effective_date: 2026-12-01", "effective_date: soon"),
            ("RET-001.2 — ", "RET-002.2 — "),
            ("RET-001.2 — ", "RET-001.2 - "),
        ]:
            with self.subTest(new=new), self.assertRaises(ValueError):
                chunk_policy(good.replace(old, new))


class ConfigTest(unittest.TestCase):
    def test_model_dimension_and_templates_each_get_a_collection(self):
        models = [EMBEDDING_MODEL, replace(EMBEDDING_MODEL, dimension=1536),
                  replace(EMBEDDING_MODEL, query_template="{text}"),
                  EmbeddingModel("a/b", 8), EmbeddingModel("a-b", 8)]
        self.assertEqual(len({collection_name(m) for m in models}), len(models))

    def test_documented_gemini_formats(self):
        self.assertEqual(EMBEDDING_MODEL.format_query("س {x}"),
                         "task: search result | query: س {x}")
        self.assertEqual(EMBEDDING_MODEL.format_document("ع", "ن"), "title: ع | text: ن")


class IndexTest(unittest.TestCase):
    def setUp(self):
        self.temp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.temp, ignore_errors=True)
        self.policies = self.temp / "policies"
        shutil.copytree(POLICIES_DIR, self.policies)
        self.chroma = self.temp / "chroma_db"
        self.embedder = FakeEmbedder()
        self.clauses = self.ingest()

    def ingest(self):
        clauses, self.newly_embedded = ingest(self.embedder, self.policies, self.chroma)
        return clauses

    def search(self, query, top_k=5):
        return search_policy(query, top_k, embedder=self.embedder, chroma_dir=self.chroma)

    def stored(self):
        return open_for_search(self.embedder.model, self.chroma).get(
            include=["embeddings", "documents", "metadatas"])

    def test_superseded_clauses_are_never_returned(self):
        superseded = [c for c in self.clauses if c.status == "superseded"]
        active = {c.clause_ref for c in self.clauses if c.status == "active"}
        self.assertTrue(superseded)
        collection = open_for_search(self.embedder.model, self.chroma)
        for clause in superseded:
            query = f"{clause.title}: {clause.text}"
            # Without the filter it would be the best match, so the filter matters.
            unfiltered = collection.query(
                query_embeddings=self.embedder.embed([query]), n_results=1)
            self.assertEqual(unfiltered["ids"][0], [clause.clause_ref])
            # Asking for everything returns every active clause and nothing else.
            found = self.search(query, top_k=len(self.clauses))
            self.assertEqual({c["clause_ref"] for c in found}, active)
            # Superseded clauses do not use up places in the top k.
            self.assertEqual(len(self.search(query, top_k=3)), 3)

    def test_superseding_a_policy_and_reingesting_hides_it(self):
        path = self.policies / "01-return-window.md"
        path.write_text(path.read_text(encoding="utf-8").replace(
            "status: active", "status: superseded"), encoding="utf-8")
        self.ingest()
        self.assertEqual(self.newly_embedded, [])  # status is not part of the vector
        found = self.search("مدة الإرجاع", top_k=100)
        self.assertTrue(found)
        self.assertNotIn("RET-001", {c["policy_id"] for c in found})

    def test_ingest_twice_changes_nothing(self):
        before = self.stored()
        self.assertEqual(len(self.newly_embedded), len(self.clauses))
        self.embedder.embedded.clear()
        self.ingest()
        self.assertEqual(self.embedder.embedded, [])
        after = self.stored()
        self.assertEqual(before["ids"], after["ids"])
        self.assertEqual(before["documents"], after["documents"])
        self.assertEqual(before["metadatas"], after["metadatas"])
        self.assertTrue((before["embeddings"] == after["embeddings"]).all())

    def test_only_an_edited_clause_is_embedded_again(self):
        path = self.policies / "04-undelivered-orders.md"
        path.write_text(path.read_text(encoding="utf-8").replace(
            "إذا لم يُسلّم الطلب بعد", "إذا لم يصل الطلب بعد"), encoding="utf-8")
        self.ingest()
        self.assertEqual(self.newly_embedded, ["RET-004.1"])
        stored = self.stored()
        self.assertIn("لم يصل", stored["documents"][stored["ids"].index("RET-004.1")])

    def test_failed_api_call_still_hides_superseded_clauses(self):
        path = self.policies / "01-return-window.md"
        path.write_text(path.read_text(encoding="utf-8").replace(
            "status: active", "status: superseded"), encoding="utf-8")
        path = self.policies / "04-undelivered-orders.md"
        path.write_text(path.read_text(encoding="utf-8").replace("بعد", "حتى الآن"),
                        encoding="utf-8")
        with patch.object(self.embedder, "embed", side_effect=RuntimeError("429")):
            with self.assertRaises(RuntimeError):
                self.ingest()
        found = self.search("مدة الإرجاع", top_k=100)
        self.assertNotIn("RET-001", {c["policy_id"] for c in found})

    def test_removed_policy_leaves_the_index(self):
        (self.policies / "06-customer-claims.md").unlink()
        self.ingest()
        self.assertFalse([i for i in self.stored()["ids"] if i.startswith("RET-006")])

    def test_exact_clause_is_found_first_with_metadata(self):
        clause = next(c for c in self.clauses if c.clause_ref == "RET-004.1")
        best = self.search(f"{clause.title}: {clause.text}")[0]
        self.assertEqual(best["clause_ref"], "RET-004.1")
        self.assertEqual(best["text"], clause.text)
        self.assertEqual(best["effective_date"], "2026-12-01")

    def test_bad_input_and_missing_index_are_refused(self):
        for query, top_k in [("", 5), ("  ", 5), ("x", 0)]:
            with self.subTest(query=query, top_k=top_k), self.assertRaises(ValueError):
                self.search(query, top_k)
        with self.assertRaises(RuntimeError):
            search_policy("x", embedder=FakeEmbedder("other/model"), chroma_dir=self.chroma)

    def test_evaluation_uses_only_the_message_and_counts_hits(self):
        cases = load_cases()
        self.embedder.embedded.clear()
        evaluate(cases, self.embedder, self.chroma)
        self.assertEqual(self.embedder.embedded, [c["customer_message"] for c in cases])

        clause = next(c for c in self.clauses if c.clause_ref == "RET-004.1")
        message = f"{clause.title}: {clause.text}"
        report = evaluate([
            {"case_id": 1, "customer_message": message, "expected_policy_ref": ["RET-004.1"]},
            {"case_id": 2, "customer_message": message, "expected_policy_ref": ["RET-009.1"]},
            {"case_id": 3, "customer_message": message,
             "expected_policy_ref": ["RET-004.1", "RET-009.1"]},
        ], self.embedder, self.chroma)
        self.assertAlmostEqual(report["hit_rate"][3], 2 / 3)
        self.assertAlmostEqual(report["all_refs"][3], 1 / 3)
        self.assertEqual([row["case_id"] for row in misses(report, 5)], [2])


if __name__ == "__main__":
    unittest.main()
