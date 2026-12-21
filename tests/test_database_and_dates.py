import json
import os
import sqlite3
import sys
import unittest
from contextlib import closing
from datetime import date
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import settings


def read_db():
    return closing(sqlite3.connect((ROOT / "returns.db").as_uri() + "?mode=ro", uri=True))


class SchemaTest(unittest.TestCase):
    def setUp(self):
        with read_db() as source:
            ddl = [row[0] for row in source.execute(
                "SELECT sql FROM sqlite_master WHERE type = 'table'")]
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        for statement in ddl:
            self.db.execute(statement)

    def refund(self, ticket_id, quantity=1):
        self.db.execute(
            "INSERT INTO refunds (ticket_id, item_id, quantity, amount_halalas, approved_by)"
            " VALUES (?, 4, ?, 12000, 'test')", (ticket_id, quantity))

    def test_ticket_without_order_id(self):
        self.db.execute("INSERT INTO tickets (order_id, message) VALUES (NULL, 'test')")

    def test_item_can_be_refunded_by_two_tickets_but_each_ticket_once(self):
        self.refund(1)
        self.refund(2)
        with self.assertRaises(sqlite3.IntegrityError):
            self.refund(2)

    def test_refund_quantity_must_be_positive(self):
        with self.assertRaises(sqlite3.IntegrityError):
            self.refund(1, quantity=0)


class DateTest(unittest.TestCase):
    def setUp(self):
        self.data = json.loads((ROOT / "eval_cases.json").read_text(encoding="utf-8"))
        patcher = patch.dict(os.environ, {"REFERENCE_DATE": self.data["reference_date"]})
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_reference_date_overrides_today(self):
        self.assertEqual(settings.today(), date(2026, 12, 21))

    def test_expected_decisions_fit_the_window_on_the_reference_date(self):
        for case in self.data["cases"]:
            delivered = case.get("order_facts", {}).get("delivered_date")
            if delivered is None:
                continue
            days = (settings.today() - date.fromisoformat(delivered)).days
            with self.subTest(case=case["case_id"]):
                self.assertEqual(days > 7, "RET-001.3" in case["expected_policy_ref"])

    def test_order_facts_match_the_database(self):
        with read_db() as db:
            for case in self.data["cases"]:
                facts = case.get("order_facts")
                if facts is None:
                    continue
                with self.subTest(case=case["case_id"]):
                    self.assertEqual(db.execute(
                        "SELECT status, delivered_date FROM orders WHERE order_id = ?",
                        (case["order_id"],)).fetchone(),
                        (facts["status"], facts["delivered_date"]))
                    items = db.execute(
                        "SELECT item_id, quantity, unit_price_halalas FROM order_items"
                        " WHERE order_id = ?", (case["order_id"],)).fetchall()
                    if case.get("intentional_unidentified_item"):
                        self.assertEqual(len(items), facts["item_count"])
                        self.assertGreater(len(items), 1)
                    else:
                        self.assertIn((case["item_id"], facts["quantity"],
                                       facts["unit_price_halalas"]), items)


if __name__ == "__main__":
    unittest.main()
