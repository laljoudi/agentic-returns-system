import runpy
import shutil

import pytest
from fastapi.testclient import TestClient

import agent
import mcp_server as mcp
from app.main import app

client = TestClient(app)  # calls the API without starting a real server


# A fake agent: no model, but it uses the real tools to refund one item of the order.
def fake_agent(order_id, message):
    ticket_id = mcp.create_ticket(message, order_id)["ticket_id"]
    item_id = mcp.get_order(order_id)["items"][0]["item_id"]
    result = mcp.create_refund(ticket_id, item_id, 1, "RET-001.2")
    return {"ticket_id": ticket_id, "decision": result["decision"], "reason": "ok", "policy_ref": "RET-001.2"}


# Before each test: a fresh temporary database, a fixed date and the fake agent.
@pytest.fixture(autouse=True)
def setup(tmp_path, monkeypatch):
    runpy.run_path(shutil.copy("setup_db.py", tmp_path))
    monkeypatch.setattr(mcp, "DB_PATH", tmp_path / "returns.db")
    monkeypatch.setenv("REFERENCE_DATE", "2026-12-21")
    monkeypatch.setattr(agent, "handle_ticket", fake_agent)


# Send a return request to the API.
def post(order_id, message="أريد إرجاع المنتج"):
    return client.post("/tickets", json={"order_id": order_id, "customer_message": message})


# POST returns the decision and the saved status.
def test_post_ticket_returns_the_decision():
    answer = post(1004)
    assert answer.status_code == 200
    assert answer.json() == {"ticket_id": 1, "status": "closed", "decision": "approve",
                             "reason": "ok", "policy_ref": "RET-001.2"}


# GET shows the ticket and its refund, or 404 if it does not exist.
def test_get_ticket_shows_its_refund():
    post(1004)
    ticket = client.get("/tickets/1").json()
    assert (ticket["order_id"], ticket["refunded_sar"]) == (1004, 120)
    assert client.get("/tickets/99").status_code == 404


# The list has only tickets with the requested status.
def test_list_tickets_by_status():
    post(1004)  # refunded at once, so it must not be in the list
    post(1003)  # 899 SAR, so it waits for a human
    tickets = client.get("/tickets?status=pending_approval").json()
    assert [(t["order_id"], t["pending_item_id"], t["refunded_sar"]) for t in tickets] == [(1003, 3, None)]


# Bad input is refused before the agent runs.
def test_bad_input():
    assert post(1004, "  ").status_code == 422  # empty message
    assert post("abc").status_code == 422
    assert client.get("/tickets?status=wrong").status_code == 422
    assert post(9999).status_code == 404  # unknown order


# If the model fails halfway, the client sees why and the ticket stays open.
def test_agent_failure_returns_503(monkeypatch):
    # Create the ticket, then fail like a model with no quota left.
    def failing_agent(order_id, message):
        mcp.create_ticket(message, order_id)
        raise ConnectionError("Rate limit or quota reached")

    monkeypatch.setattr(agent, "handle_ticket", failing_agent)
    answer = post(1004)
    assert answer.status_code == 503
    assert "Rate limit or quota reached" in answer.json()["detail"]
    assert client.get("/tickets/1").json()["status"] == "open"
