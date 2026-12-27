# Agentic Returns Processing System

An AI agent that reads a customer's return request in Arabic and approves it, rejects it,
or passes it to a human. The store, data and refunds are fictional and simulated.

```text
customer message -> FastAPI -> agent (LLM) -> MCP server
                                                |-> database
                                                |-> policy search (RAG)
```

## How it works

- **RAG** finds the policy clauses that match the request.
- **The agent** reads the order and the clauses, then decides.
- **The MCP server** gives the agent its tools and enforces the refund rules.
- **A human** must approve big refunds. The agent cannot.

## MCP tools

| Tool | What it does |
|---|---|
| `get_order` | Reads an order, its items and the days since delivery |
| `search_policy` | Finds the closest active policy clauses |
| `create_ticket` | Saves the customer's request |
| `create_refund` | Checks the rules, then refunds or holds for a human |
| `record_decision` | Saves a decision that moves no money, such as a rejection |
| `escalate_ticket` | Sends an unclear case to a human |

## Tech stack

Python, FastAPI, MCP, ChromaDB, SQLite, Gemini embeddings, any OpenAI-compatible LLM, pytest

## Quick start

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env                      # then add your two API keys
.venv/bin/python setup_db.py              # create the database
.venv/bin/python -m rag.build_index       # create the policy index
./check.sh                                # run the offline tests
.venv/bin/uvicorn app.main:app            # start the API and keep it running
```

In a second terminal (this calls the real model):

```bash
curl -X POST http://127.0.0.1:8000/tickets \
  -H "Content-Type: application/json" \
  -d '{"order_id": 1006, "customer_message": "أريد إرجاع المنتج، لم أفتحه وهو سليم"}'
```

Note: set `REFERENCE_DATE=2026-12-21` in `.env`, so the demo orders stay inside the return window.

## Rules enforced in code

- Returns are accepted up to day 7 after delivery.
- Refunds above 500 SAR per order wait for a human.
- One ticket is never refunded twice.
- The refund amount comes from the database, not from the model.

## Limits

- Approving a held refund is not built yet, and the API has no login.
- The product's condition comes only from the customer's message.
- If the first model call fails, the customer's message is not saved.

More: [docs/DETAILS.md](docs/DETAILS.md) | [MIT License](LICENSE)
