import runpy
import shutil
import sqlite3

import pytest

import mcp_server as mcp


# Before each test: build a fresh temporary database with setup_db.py and fix the date.
@pytest.fixture(autouse=True)
def temporary_database(tmp_path, monkeypatch):
    # setup_db.py creates returns.db beside itself, so we run a copy of it.
    runpy.run_path(shutil.copy("setup_db.py", tmp_path))
    monkeypatch.setattr(mcp, "DB_PATH", tmp_path / "returns.db")
    monkeypatch.setenv("REFERENCE_DATE", "2026-12-21")


# Run one SQL statement on the temporary database and return the first row.
def sql(statement):
    with mcp.connect() as db, db:
        return db.execute(statement).fetchone()


# Open a ticket for the order and try to refund one of its items.
def refund(order_id, item_id, quantity=1):
    ticket_id = mcp.create_ticket("test", order_id)["ticket_id"]
    return mcp.create_refund(ticket_id, item_id, quantity)


# Count all refunds in the database.
def refund_count():
    return sql("SELECT COUNT(*) FROM refunds")[0]


# An order shows its days since delivery and the units already refunded.
def test_get_order():
    refund(1004, 4)
    order = mcp.get_order(1004)
    assert order["days_since_delivery"] == 2
    assert order["items"][0]["refunded_quantity"] == 1
    assert mcp.get_order(1005)["days_since_delivery"] is None
    assert "error" in mcp.get_order(9999)


# Without REFERENCE_DATE, "today" is the real date in Saudi Arabia.
def test_real_date_is_used_without_reference_date(monkeypatch):
    monkeypatch.delenv("REFERENCE_DATE")
    assert mcp.today() == mcp.datetime.now(mcp.SAUDI_TIME).date()


# A ticket may have no order number, but not an unknown one.
def test_create_ticket():
    assert "ticket_id" in mcp.create_ticket("no order number")
    assert "error" in mcp.create_ticket("test", 9999)


# Escalating saves the reason and works only once.
def test_escalate_ticket():
    ticket_id = mcp.create_ticket("no order number")["ticket_id"]
    mcp.escalate_ticket(ticket_id, "missing order")
    assert tuple(sql("SELECT status, decision, reason FROM tickets")) == (
        "escalated", "escalate", "missing order")
    assert "error" in mcp.escalate_ticket(ticket_id, "again")


# A decision closes the ticket. The agent cannot record needs_approval by itself.
def test_record_decision_closes_an_open_ticket_once():
    ticket_id = mcp.create_ticket("test", 2002)["ticket_id"]
    assert "error" in mcp.record_decision(ticket_id, "needs_approval", "test", None)
    mcp.record_decision(ticket_id, "reject", "day 8", "RET-001.3")
    assert tuple(sql("SELECT status, decision, reason, policy_ref FROM tickets")) == (
        "closed", "reject", "day 8", "RET-001.3")
    assert "error" in mcp.record_decision(ticket_id, "approve", "again", None)


# After an escalation, no tool can refund, approve or hold the ticket.
def test_escalated_ticket_is_never_approvable():
    ticket_id = mcp.create_ticket("test", 2007)["ticket_id"]  # 501 SAR: would need approval
    mcp.escalate_ticket(ticket_id, "test")
    assert "error" in mcp.create_refund(ticket_id, 11, 1)
    assert "error" in mcp.record_decision(ticket_id, "approve", "test", None)
    assert tuple(sql("SELECT status, pending_item_id FROM tickets")) == ("escalated", None)
    with pytest.raises(sqlite3.IntegrityError):  # the database refuses it too
        sql("UPDATE tickets SET status = 'pending_approval'")


# No refund for an unknown ticket or one that is not open.
def test_ticket_must_exist_and_be_open():
    assert "not open" in mcp.create_refund(99, 4, 1)["error"]
    ticket_id = mcp.create_ticket("test", 1004)["ticket_id"]
    mcp.escalate_ticket(ticket_id, "test")
    assert "not open" in mcp.create_refund(ticket_id, 4, 1)["error"]


# No refund for an item from another order.
def test_item_must_belong_to_the_order():
    assert "not in this ticket's order" in refund(1004, 1)["error"]
    assert "error" in refund(None, 1)  # a ticket without an order


# No refund before delivery, or when the delivery date is missing.
def test_order_must_be_delivered():
    assert "not delivered" in refund(1005, 5)["error"]
    assert "no delivery date" in refund(2010, 13)["error"]


# The return window includes day 7.
def test_day_7_is_allowed_and_day_8_is_not():
    assert refund(1006, 6)["decision"] == "approve"
    assert "Day 8" in refund(2002, 10)["error"]


# Only units that were bought and not yet refunded can be refunded.
def test_quantity_must_be_positive_and_not_exceed_the_order():
    for quantity in (0, -1, 3):  # item 4 has 2 units
        assert "Quantity" in refund(1004, 4, quantity)["error"]
    refund(1004, 4, 1)
    assert "at most 1" in refund(1004, 4, 2)["error"]


# 500 SAR is still allowed, and the amount comes from the database.
def test_exactly_500_sar_is_refunded_with_the_database_amount():
    assert refund(2008, 12) == {"decision": "approve", "refunded_sar": 500}


# Above 500 SAR nothing is paid: the refund waits for a human.
def test_501_sar_needs_approval():
    assert refund(2007, 11)["decision"] == "needs_approval"
    assert tuple(sql("""SELECT status, decision, pending_item_id, pending_quantity
        FROM tickets""")) == ("pending_approval", "needs_approval", 11, 1)
    assert refund_count() == 0


# The cited clause is saved with a paid refund.
def test_policy_ref_is_saved_when_refunded():
    ticket_id = mcp.create_ticket("test", 1006)["ticket_id"]
    mcp.create_refund(ticket_id, 6, 1, "RET-001.2")
    assert tuple(sql("SELECT status, policy_ref FROM tickets")) == ("closed", "RET-001.2")


# The cited clause is saved with a held refund too.
def test_policy_ref_is_saved_when_held_for_approval():
    ticket_id = mcp.create_ticket("test", 2007)["ticket_id"]
    mcp.create_refund(ticket_id, 11, 1, "RET-005.1")
    assert tuple(sql("SELECT status, policy_ref FROM tickets")) == ("pending_approval", "RET-005.1")


# Two refunds of 300 SAR on one order: the second one needs approval.
def test_splitting_a_refund_cannot_bypass_the_limit():
    sql("UPDATE order_items SET unit_price_halalas = 30000 WHERE item_id = 4")  # 2 x 300 SAR
    assert refund(1004, 4, 1)["decision"] == "approve"
    assert refund(1004, 4, 1)["decision"] == "needs_approval"
    assert refund_count() == 1


# One ticket gives one refund at most.
def test_same_ticket_is_never_refunded_twice():
    ticket_id = mcp.create_ticket("test", 1004)["ticket_id"]
    assert mcp.create_refund(ticket_id, 4, 1)["decision"] == "approve"
    assert "not open" in mcp.create_refund(ticket_id, 4, 1)["error"]
    assert refund_count() == 1
