import os
import sqlite3
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from dotenv import load_dotenv
from mcp.server.mcpserver import MCPServer

from rag.search import search_policy as find_clauses

DB_PATH = "returns.db"
RETURN_DAYS = 7
APPROVAL_LIMIT_HALALAS = 50000  # 500 SAR
SAUDI_TIME = timezone(timedelta(hours=3))

os.chdir(Path(__file__).parent)  # our paths are relative, but Claude Desktop starts elsewhere
load_dotenv()  # reads .env
server = MCPServer("returns")


# Return REFERENCE_DATE from .env if set, otherwise today's date in Saudi Arabia.
def today():
    fixed = os.getenv("REFERENCE_DATE")
    return date.fromisoformat(fixed) if fixed else datetime.now(SAUDI_TIME).date()


# Open the database; rows can be read by column name.
def connect():
    db = sqlite3.connect(DB_PATH)
    db.row_factory = sqlite3.Row
    return closing(db)  # closes the database at the end of a "with" block


# Give the agent the facts about one order.
@server.tool(description="Get an order, its items, and the days since delivery.")
def get_order(order_id: int) -> dict:
    with connect() as db:
        order = db.execute("SELECT * FROM orders WHERE order_id = ?", (order_id,)).fetchone()
        if order is None:
            return {"error": f"Order {order_id} does not exist"}
        # LEFT JOIN keeps items without refunds; COALESCE turns their empty sum into 0.
        items = db.execute("""SELECT i.item_id, p.name, i.quantity, i.unit_price_halalas,
                p.returnable_if_opened, COALESCE(SUM(r.quantity), 0) AS refunded_quantity
            FROM order_items i JOIN products p ON p.product_id = i.product_id
            LEFT JOIN refunds r ON r.item_id = i.item_id
            WHERE i.order_id = ? GROUP BY i.item_id""", (order_id,)).fetchall()
    delivered = order["delivered_date"]  # None if not delivered; delivery day = day 0
    days = (today() - date.fromisoformat(delivered)).days if delivered else None
    return {**dict(order), "days_since_delivery": days, "items": [dict(item) for item in items]}


# Let the agent search the active policy clauses, using the RAG code.
@server.tool(description="Find the active return policy clauses most relevant to a query.")
def search_policy(query: str, top_k: int = 5) -> list[dict]:
    return find_clauses(query, top_k)


# Save a customer message as a new open ticket.
@server.tool(description="Create a ticket. Leave order_id empty if the customer gave none.")
def create_ticket(message: str, order_id: int | None = None) -> dict:
    with connect() as db, db:  # the second "db" saves the changes, or undoes them on an error
        if order_id is not None and "error" in get_order(order_id):
            return {"error": f"Order {order_id} does not exist"}
        ticket = db.execute("INSERT INTO tickets (order_id, message) VALUES (?, ?)", (order_id, message))
        return {"ticket_id": ticket.lastrowid}


# Refund an item only if every rule allows it, whatever the agent says.
# policy_ref is the clause the agent cites, e.g. "RET-001.2"; we save it on the ticket.
@server.tool(description="Refund an item. Refunds above 500 SAR per order wait for a human.")
def create_refund(ticket_id: int, item_id: int, quantity: int, policy_ref: str | None = None) -> dict:
    with connect() as db, db:
        db.execute("BEGIN IMMEDIATE")  # lock, so two calls at once cannot both pass the checks
        ticket = db.execute("SELECT * FROM tickets WHERE ticket_id = ?", (ticket_id,)).fetchone()
        # A refunded ticket is closed, so this also stops a second refund.
        if ticket is None or ticket["status"] != "open":
            return {"error": f"Ticket {ticket_id} does not exist or is not open"}
        order = get_order(ticket["order_id"])
        if "error" in order:
            return order
        item = next((i for i in order["items"] if i["item_id"] == item_id), None)  # None if not found
        if item is None:
            return {"error": f"Item {item_id} is not in this ticket's order"}
        days = order["days_since_delivery"]
        if order["status"] != "delivered" or days is None:
            return {"error": "The order is not delivered or has no delivery date"}
        if not 0 <= days <= RETURN_DAYS:
            return {"error": f"Day {days} is outside the {RETURN_DAYS}-day return window"}
        left = item["quantity"] - item["refunded_quantity"]
        if not 1 <= quantity <= left:
            return {"error": f"Quantity must be at least 1 and at most {left} (units left to refund)"}
        amount = quantity * item["unit_price_halalas"]
        # Add earlier refunds of the order, so splitting a refund cannot avoid the limit.
        earlier = sum(i["refunded_quantity"] * i["unit_price_halalas"] for i in order["items"])
        if earlier + amount > APPROVAL_LIMIT_HALALAS:
            reason = f"Refund of {amount / 100} SAR needs human approval"
            db.execute("""UPDATE tickets SET status = 'pending_approval', decision = 'needs_approval',
                reason = ?, policy_ref = ?, pending_item_id = ?, pending_quantity = ?
                WHERE ticket_id = ?""", (reason, policy_ref, item_id, quantity, ticket_id))
            return {"decision": "needs_approval", "reason": reason}
        db.execute("""INSERT INTO refunds (ticket_id, item_id, quantity, amount_halalas, approved_by)
            VALUES (?, ?, ?, ?, 'system')""", (ticket_id, item_id, quantity, amount))
        db.execute("""UPDATE tickets SET status = 'closed', decision = 'approve', policy_ref = ?
            WHERE ticket_id = ?""", (policy_ref, ticket_id))
        return {"decision": "approve", "refunded_sar": amount / 100}


# Save a decision that moves no money, and stop work on the ticket.
@server.tool(description="Record reject, approve (without a refund) or escalate on an open ticket.")
def record_decision(ticket_id: int, decision: str, reason: str, policy_ref: str | None) -> dict:
    if decision not in ("reject", "approve", "escalate"):
        return {"error": "Decision must be reject, approve or escalate"}
    status = "escalated" if decision == "escalate" else "closed"  # escalated = a human must look
    with connect() as db, db:
        changed = db.execute("""UPDATE tickets SET status = ?, decision = ?, reason = ?, policy_ref = ?
            WHERE ticket_id = ? AND status = 'open'""",
                             (status, decision, reason, policy_ref, ticket_id)).rowcount
    if changed == 0:
        return {"error": f"Ticket {ticket_id} does not exist or is not open"}
    return {"decision": decision, "reason": reason}


# Hand an open ticket to a human.
@server.tool(description="Send an open ticket to a human, with the reason.")
def escalate_ticket(ticket_id: int, reason: str) -> dict:
    return record_decision(ticket_id, "escalate", reason, None)


# Talk to the client over stdin/stdout (the stdio transport).
if __name__ == "__main__":
    server.run()
