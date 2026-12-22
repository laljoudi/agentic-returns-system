from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, StringConstraints

import agent
from mcp_server import connect, get_order

app = FastAPI(title="Agentic Returns Processing System")
Id = Annotated[int, Field(ge=1, le=2**63 - 1)]  # the largest number SQLite can store


# What the customer sends. FastAPI answers 422 by itself if the data does not fit.
class TicketRequest(BaseModel):
    order_id: Id | None = None
    customer_message: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class Decision(BaseModel):  # what POST /tickets returns
    ticket_id: int
    status: str
    decision: str | None
    reason: str | None
    policy_ref: str | None


class Ticket(Decision):  # what the GET endpoints return: the Decision fields plus these
    order_id: int | None
    message: str
    pending_item_id: int | None  # the refund waiting for a human, if any
    pending_quantity: int | None
    refunded_sar: float | None  # None if nothing was refunded


# Read the tickets where a column has this value. LEFT JOIN keeps tickets without a refund.
def read_tickets(column, value):
    sql = f"""SELECT tickets.*, amount_halalas / 100.0 AS refunded_sar
        FROM tickets LEFT JOIN refunds USING (ticket_id) WHERE {column} = ?"""
    with connect() as db:
        return [dict(row) for row in db.execute(sql, (value,))]


# Let the agent decide a new request. Plain "def", because handle_ticket starts its own async loop.
@app.post("/tickets")
def create_ticket(request: TicketRequest) -> Decision:
    if request.order_id is not None and "error" in get_order(request.order_id):
        raise HTTPException(404, f"Order {request.order_id} does not exist")
    try:
        result = agent.handle_ticket(request.order_id, request.customer_message)
        if result["ticket_id"] is None:
            raise RuntimeError(f"no ticket was created. {result['reason']}")
    except Exception as error:  # model error or quota: a ticket the agent already created stays open
        raise HTTPException(503, f"The agent failed: {error}")
    return {**result, "status": get_ticket(result["ticket_id"])["status"]}


# List the tickets with one status, e.g. those waiting for a human.
@app.get("/tickets")
def list_tickets(status: Literal["open", "pending_approval", "escalated", "closed"]) -> list[Ticket]:
    return read_tickets("status", status)


# Show one ticket.
@app.get("/tickets/{ticket_id}")
def get_ticket(ticket_id: Id) -> Ticket:
    tickets = read_tickets("ticket_id", ticket_id)
    if not tickets:
        raise HTTPException(404, f"Ticket {ticket_id} does not exist")
    return tickets[0]
