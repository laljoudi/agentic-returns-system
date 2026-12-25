# Agentic Returns Processing System

An AI agent that handles return requests for an online store. A customer sends an
order number and a message in Arabic. The agent reads the order, finds the matching
policy clause, and then approves the return, rejects it, escalates it to a human, or
holds a large refund for human approval. It combines retrieval (RAG), an MCP server,
a tool-calling agent and a small API, written in plain Python without an agent
framework.

**The store, its customers and its policies are fictional, and all refunds are
simulated.** No real money or personal data is involved.

## How it works

```text
customer message (+ order_id)
            |
            v
     FastAPI (app/main.py)
            |
            v
     agent (agent.py)  <------>  language model
            |
            v
     MCP server (mcp_server.py)
        |                 |
        v                 v
    database        policy search (RAG)
    (SQLite)        (ChromaDB)
```

## Tech stack

Python 3.12, FastAPI, MCP Python SDK, OpenAI Python client (for any
OpenAI-compatible model), Gemini embeddings, ChromaDB, SQLite, pytest.

### Why each part exists

| Part | Why it exists |
|---|---|
| RAG | Finds the policy clauses closest to the customer's case, so the agent decides from the store's text and can cite a clause. |
| MCP server | Gives the agent a fixed list of tools and checks the refund rules in code. |
| Agent | Lets the model choose the next tool, runs it, and repeats until there is a decision or 8 steps have passed. |
| API | Lets other programs send a request and read tickets over HTTP. |

## Project structure

```text
.
├── agent.py             the agent loop and its prompt
├── mcp_server.py        the MCP tools and the refund rules
├── setup_db.py          creates returns.db with fictional orders
├── evaluate_agent.py    runs the agent on the labeled cases
├── eval_cases.json      16 labeled cases
├── check.sh             runs the offline tests
├── requirements.txt     Python packages
├── .env.example         template for the settings
├── app/
│   └── main.py          the FastAPI endpoints
├── rag/
│   ├── build_index.py   embeds the policy clauses and saves them in ChromaDB
│   ├── search.py        finds the closest active clauses
│   └── evaluate.py      measures the policy search alone
├── policies/            the return policies in Arabic, one file per policy
├── results/             saved evaluation runs
└── tests/
    ├── test_agent.py    agent loop and evaluation script
    ├── test_api.py      API endpoints
    ├── test_mcp.py      tools and refund rules
    └── test_rag.py      policy search
```

## Quick start

You need Python 3.12, a Gemini API key for the policy search, and a language model:
either a Groq API key or a local Ollama model.

> **Privacy:** Google may use content sent through the Gemini free tier to improve its
> products. Policy texts and customer messages are sent to Gemini, so use only dummy
> data. See the [Gemini API terms](https://ai.google.dev/gemini-api/terms).

### 1. Install

```bash
cd /path/to/project
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env
```

### 2. Fill in `.env`

```bash
GEMINI_API_KEY=
REFERENCE_DATE=2026-12-21
LLM_BASE_URL=https://api.groq.com/openai/v1
LLM_MODEL=openai/gpt-oss-120b
LLM_API_KEY=
LLM_PAUSE_SECONDS=15
```

- `REFERENCE_DATE` fixes "today" for the demo orders. Keep it: with the real date,
  every demo order soon falls outside the 7-day return window. If it is empty, the real
  date is used.
- `LLM_API_KEY` is your [Groq key](https://console.groq.com/keys).
- `LLM_PAUSE_SECONDS` is the wait before each model call. It helps to stay under the
  provider's per-minute limits.
- To use a local model, use the Ollama block in `.env.example`. Start Ollama with
  `OLLAMA_CONTEXT_LENGTH=8192 ollama serve`, because the prompt may not fit in its
  default context.

Never commit `.env`. It is already in `.gitignore`.

### 3. Create the database and the policy index

```bash
.venv/bin/python setup_db.py
.venv/bin/python -m rag.build_index
```

The second command calls Gemini to embed the policies.

### 4. Run the tests

```bash
./check.sh
```

The tests run offline. They need no API key and call no model.

### 5. Run the API

```bash
.venv/bin/uvicorn app.main:app
```

Interactive documentation is at http://127.0.0.1:8000/docs.

Send a return request. This calls the real model, and with a 15-second pause it takes
a minute or more:

```bash
curl -X POST http://127.0.0.1:8000/tickets \
  -H "Content-Type: application/json" \
  -d '{"order_id": 1006, "customer_message": "أريد إرجاع المنتج، لم أفتحه وهو سليم"}'
```

Show one ticket:

```bash
curl http://127.0.0.1:8000/tickets/1
```

List the tickets with one status (`open`, `pending_approval`, `escalated` or `closed`):

```bash
curl "http://127.0.0.1:8000/tickets?status=pending_approval"
```

| Code | Meaning |
|---|---|
| 422 | Bad input, such as an empty message or an unknown status |
| 404 | The order or the ticket does not exist |
| 503 | The agent failed (model error or quota). The message says why |

## Try the MCP server alone

Both options below use the real `returns.db`, so a refund made there is saved. The
`search_policy` tool calls Gemini.

**MCP Inspector** (needs Node.js):

```bash
npx @modelcontextprotocol/inspector@1.0.9 .venv/bin/python mcp_server.py
```

**Claude Desktop:** open Settings > Developer > Edit Config, add this, and restart the
app. Replace `/path/to/project` with the full path of this folder:

```json
{
  "mcpServers": {
    "returns": {
      "command": "/path/to/project/.venv/bin/python",
      "args": ["/path/to/project/mcp_server.py"]
    }
  }
}
```

## Design decisions

- **Hard rules are in code, not only in the prompt.** Whatever the model says,
  `create_refund` enforces these:
  - **7-day window:** the order must be delivered, at most 7 days ago. The delivery day
    is day 0.
  - **500 SAR limit:** if the order's refunds would pass 500 SAR in total, nothing is
    paid and the ticket waits for a human. Exactly 500 SAR is allowed.
  - **Quantity cap:** no more units than were bought and not yet refunded.
  - **No double refunds:** one ticket gives one refund at most.
  - **Amount from the database:** the server computes it. The model cannot choose it.
- **The agent has no tool to approve a held refund.** Only a human may do that.
- **The agent receives only `order_id` and the customer's message.** It must look up
  every other fact with its tools.
- **Old policies are filtered out by metadata.** Every clause is stored with its policy's
  status, and the search returns only `active` clauses. A superseded policy is kept in
  the data to test this.
- **No silent retries of the language model.** On a quota error or timeout, the agent
  stops and says why.

## How evaluation works

`eval_cases.json` has 16 labeled cases. Each has an order number, a customer message, the
expected decision and the accepted policy clauses. The agent sees only the order number
and the message, and each case runs on its own copy of the database.

Two metrics are reported:

- **Decision accuracy:** how often the decision is the expected one.
- **Policy citation:** how often the cited clause is one of the accepted clauses.

The report also shows the refunded amount of each case. Compare it by hand, because it is
not part of the score.

```bash
.venv/bin/python evaluate_agent.py --dry-run --out results/my_run.json   # estimate the calls
.venv/bin/python evaluate_agent.py --out results/my_run.json             # run all cases
.venv/bin/python evaluate_agent.py --cases 7,13 --out results/my_run.json   # run some cases
.venv/bin/python -m rag.evaluate                                         # policy search only
```

Except for `--dry-run`, these commands call real models. Each finished case is saved at
once. If the quota runs out, run the same command again later to continue with the missing
cases. Add `--force` to run saved cases again.

## Known limits

- **A failed first call leaves no ticket.** The agent creates the ticket in its first
  step. If the model fails before that, the customer's message is not saved. If it fails
  later, the ticket stays `open`.
- **`GET` may show a null reason or clause.** The database does not store the reason of an
  approved ticket or the clause of an escalated one.
- **Some rules depend on the model.** It judges which product is meant, its condition and
  the requested quantity. The code cannot check these against the message.
- **The product condition comes from the customer's claim.** Nobody checks whether the
  product is really damaged or unopened.
- **A correct decision can come with the wrong clause or reason,** so a human should not
  rely on the explanation alone.
- **The evaluation set is small and not independent.** The prompt was improved after seeing
  errors on the same cases, so results on them do not show how the agent does on new
  cases. Answers can also change between runs.
- **There is only one dummy dataset.** Real orders and messages would be more varied.
- **The API has no login.** Run it only on your own machine.

## Future work

- **Approve and reject endpoints with authentication.** They must accept only tickets with
  status `pending_approval`. An `escalated` ticket must never be approvable, because it
  has no checked refund behind it.
- **Save the customer's message before the agent runs,** so a failed model call never loses
  a request.
- **Check the refunded amount and quantity in the evaluation,** not only the decision.
- **Test on new cases** that were not used to improve the prompt.

## License

This project is released under the [MIT License](LICENSE).
