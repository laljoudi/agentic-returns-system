import json
import re
import sqlite3
import sys
import unittest
from contextlib import closing
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eval_inputs import agent_input

DECISIONS = {"approve", "reject", "escalate", "needs_approval"}


class EvaluationCasesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = json.loads((ROOT / "eval_cases.json").read_text(encoding="utf-8"))["cases"]
        cls.db = sqlite3.connect((ROOT / "returns.db").as_uri() + "?mode=ro", uri=True)
        cls.active_refs = set()
        for policy in (ROOT / "policies").glob("*.md"):
            text = policy.read_text(encoding="utf-8")
            metadata = text.split("---", 2)[1]
            if re.search(r"^status: active\s*$", metadata, re.M):
                cls.active_refs.update(re.findall(r"^(RET-\d+\.\d+) — ", text, re.M))

    @classmethod
    def tearDownClass(cls):
        cls.db.close()

    def test_decisions(self):
        for case in self.cases:
            with self.subTest(case=case["case_id"]):
                self.assertIn(case["expected_decision"], DECISIONS)

    def test_orders(self):
        for case in self.cases:
            with self.subTest(case=case["case_id"]):
                if case["order_id"] is None:
                    self.assertTrue(case.get("intentional_missing_order_id"))
                else:
                    self.assertIsNotNone(self.db.execute(
                        "SELECT 1 FROM orders WHERE order_id = ?", (case["order_id"],)
                    ).fetchone())

    def test_policy_references(self):
        for case in self.cases:
            with self.subTest(case=case["case_id"]):
                self.assertTrue(case["expected_policy_ref"])
                for ref in case["expected_policy_ref"]:
                    self.assertIn(ref, self.active_refs)

    def test_agent_input_contains_only_allowed_fields(self):
        for case in self.cases:
            with self.subTest(case=case["case_id"]):
                self.assertEqual(agent_input(case), {
                    "order_id": case["order_id"],
                    "customer_message": case["customer_message"],
                })

    def test_database_decision_constraint(self):
        ddl = self.db.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'tickets'"
        ).fetchone()[0]
        with closing(sqlite3.connect(":memory:")) as scratch:
            scratch.execute(ddl)
            for decision in DECISIONS:
                scratch.execute(
                    "INSERT INTO tickets (order_id, message, decision) VALUES (1, 'test', ?)",
                    (decision,),
                )
            with self.assertRaises(sqlite3.IntegrityError):
                scratch.execute(
                    "INSERT INTO tickets (order_id, message, decision) VALUES (1, 'test', ?)",
                    ("invalid",),
                )


if __name__ == "__main__":
    unittest.main()
