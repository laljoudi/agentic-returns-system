# Agentic Returns Processing System

## What it does

A customer sends an order number and a message in Arabic, asking to return a
product. An AI agent reads the order, finds the matching policy clause, and
decides: approve, reject, escalate to a human, or hold a large refund for human
approval. This is a learning project for a fictional Saudi store: all data is dummy
data and refunds are simulated.

```text
customer message + order_id
            |
            v
     FastAPI (app/main.py)
            |
            v
     agent (agent.py)  <------>  language model (Groq or Ollama)
            |
            v
     MCP server (mcp_server.py)
        |                 |
        v                 v
  database            policy search
  (returns.db)        (rag/ + chroma_db/)
```

## Tech stack

Python 3.12, FastAPI, MCP Python SDK, OpenAI Python client (for any
OpenAI-compatible model), Gemini embeddings (`gemini-embedding-2`), ChromaDB, SQLite
and pytest.

### Why each part exists

| Part | Why it exists |
|---|---|
| RAG (`rag/`) | Finds the policy clauses closest to the customer's case, so the agent decides from the store's text and can cite a clause. |
| MCP server (`mcp_server.py`) | Gives the agent a fixed list of tools and checks the refund rules in code. |
| Agent (`agent.py`) | Lets the model choose the next tool, runs it, and repeats until there is a decision, for at most 8 steps. |
| API (`app/main.py`) | Lets other programs send a request and read tickets over HTTP. |

## Setup and run

### 1. Install

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env     # skip this if you already have a .env
```

### 2. Fill in `.env`

| Variable | Meaning |
|---|---|
| `GEMINI_API_KEY` | Always needed: policy search uses Gemini embeddings |
| `REFERENCE_DATE` | The fixed "today" for the demo data. Empty means the real date |
| `LLM_BASE_URL` | Address of the model provider |
| `LLM_MODEL` | Name of the model |
| `LLM_API_KEY` | Key of the model provider |
| `LLM_PAUSE_SECONDS` | Wait before each model call, to stay under the provider's limits |

`.env.example` has a ready block for each option:

- **Groq (cloud):** create a key at https://console.groq.com/keys. Keep
  `LLM_PAUSE_SECONDS=15` on the free tier.
- **Ollama (local):** install it from https://ollama.com/download, quit the app from
  the menu bar, and run `OLLAMA_CONTEXT_LENGTH=8192 ollama serve`. In another
  terminal, download the model once with `ollama pull qwen3.5:4b` (3.3 GB). This
  option has not been evaluated.

### 3. Create the database and the policy index

```bash
.venv/bin/python setup_db.py             # creates returns.db
.venv/bin/python -m rag.build_index      # calls Gemini to embed the policies
```

### 4. Run the tests

```bash
./check.sh
```

This one command runs all tests offline. It needs no API key and calls no model.

### 5. Run the evaluation

These commands call the real model, except `--dry-run`:

```bash
.venv/bin/python evaluate_agent.py --dry-run --out results_new.json   # estimate the calls
.venv/bin/python evaluate_agent.py --out results_new.json             # full run
.venv/bin/python evaluate_agent.py --cases 7,13 --force                      # repeat some cases
.venv/bin/python -m rag.evaluate                                             # policy search only
```

Each finished case is saved at once. If the quota runs out, run the same command
again later and it continues with the missing cases. Without `--out`, results go to
`results.json`, which already holds run 1. The final run is in
`results_run2_final.json`. `--force` alone saves to
`results_rerun.json`.

### 6. Run the API

```bash
.venv/bin/uvicorn app.main:app
```

Send a return request. This calls the real model, and with a 15-second pause it takes
a minute or more:

```bash
curl -X POST http://127.0.0.1:8000/tickets \
  -H "Content-Type: application/json" \
  -d '{"order_id": 1004, "customer_message": "أريد إرجاع المنتج، لم أفتحه"}'
```

Show one ticket:

```bash
curl http://127.0.0.1:8000/tickets/1
```

List the tickets that wait for human approval:

```bash
curl "http://127.0.0.1:8000/tickets?status=pending_approval"
```

| Code | Meaning |
|---|---|
| 422 | Bad input, such as an empty message or an unknown status |
| 404 | The order or the ticket does not exist |
| 503 | The agent failed (model error or quota). The message says why |

## Design decisions

- **Hard rules are in code, not only in the prompt.** Whatever the model says,
  `create_refund` checks these:
  - The order is delivered, and at most 7 days ago (the delivery day is day 0).
  - If the order's refunds would pass 500 SAR in total, nothing is paid: the ticket
    waits for a human. Exactly 500 SAR is allowed.
  - A ticket can be refunded only once.
  - The quantity cannot be more than the units bought and not yet refunded.
- **The agent has no tool to approve a held refund.** Only a human may do that.
- **The agent receives only `order_id` and the customer's message.** It must look up
  everything else, and the evaluation never shows it the expected answer.
- **Old policies are filtered out.** Policy search returns only clauses with
  `status: active`, so the agent never sees the superseded 14-day policy.
- **No silent retries.** On a quota error or timeout the agent stops and says why.

The model still judges the product condition, which product is meant, and the
requested quantity. The code cannot check these against the message.

## Evaluation

16 cases written for this project. The agent used `openai/gpt-oss-120b` on Groq, and
policy search used `gemini-embedding-2`.

### Policy search alone

Searching with only the customer's message finds an expected clause in 11 of 16 cases:
a **68.8% hit rate**, both in the top 3 and in the top 5. Some clauses depend on order
facts that are not in the message, such as the delivery status or the amount. This is
why the prompt tells the agent to add those facts to its search.

### Run 1: all 16 cases, before the fixes

| Metric | Result |
|---|---|
| Decision accuracy | 14/16 = 87.5% |
| Policy_ref hit rate | 12/16 = 75.0% |

Both wrong decisions were cases that needed human approval: 7 (501 SAR) and 13
(700 SAR, damaged). The agent escalated them. It understood that a human was needed,
but the prompt never said that `create_refund` itself holds refunds above 500 SAR.

The four policy_ref misses, with our own judgement:

| Case | Expected | Agent | Is the agent's clause reasonable? |
|---|---|---|---|
| 10: delivery date unknown | RET-007.1 | RET-001.1 | Partly. It explains why the date matters, not why to escalate. |
| 11: damage unclear | RET-002.1 or RET-003.2 | RET-002.3 | No. It covers an unknown opened state, but the product was opened. |
| 13: damaged, 700 SAR | RET-003.1 or RET-005.1 | RET-003.3 | Yes. It requires human approval above 500 SAR for damaged items. |
| 15: no order number | RET-007.1 | RET-007.4 | No. It covers an order with several products. |

### Fixes made after seeing the errors

Only the prompt changed. The policies, cases and server stayed the same.

1. **Large refunds:** always call `create_refund` for an eligible return, even above
   500 SAR, because the server holds it for a human.
2. **Quantity:** refund only the quantity the customer asked for. In run 1, case 4
   counted as correct, but the agent refunded 2 units (240 SAR) instead of 1 (120 SAR).

### Partial rerun: cases 4, 5, 7 and 13

| Case | Expected | Run 1 | Rerun | Clause in rerun |
|---|---|---|---|---|
| 4 | approve | approve, 240 SAR (should be 120) | **escalate (wrong)** | RET-002.3 (miss) |
| 5 | approve | approve, 120 SAR | approve, 120 SAR | RET-003.1 (hit) |
| 7 | needs_approval | escalate (wrong) | needs_approval | RET-001.2 (miss) |
| 13 | needs_approval | escalate (wrong) | needs_approval | RET-003.3 (miss) |

- Fix 1 worked on both cases it was written for.
- Fix 2 had mixed results. Case 4 no longer refunds too much, but the agent
  called the quantity unclear and escalated. Case 5 has the same order and also says "the
  product", and it was approved, so the agent does not apply the rule consistently.
- Decisions improved from 2/4 to 3/4 on these cases, but policy_ref fell from 3/4 to
  1/4.
- These four cases were not picked at random, so this is not a new overall score.

### Final full run

One run of all 16 cases with both fixes, using `openai/gpt-oss-120b` through Groq
(`results_run2_final.json`).

| Metric | Run 1 (before the fixes) | Final run |
|---|---|---|
| Decision accuracy | 14/16 = 87.5% | 16/16 = 100% |
| Policy_ref hit rate | 12/16 = 75.0% | 10/16 = 62.5% |

Every approved case, with the refunded amount. The other cases refunded nothing.

| Case | Correct amount | Run 1 | Final run |
|---|---|---|---|
| 1 | 95 SAR | 95 SAR | 95 SAR |
| 4 | 120 SAR | **240 SAR (wrong)** | 120 SAR |
| 5 | 120 SAR | 120 SAR | 120 SAR |
| 8 | 500 SAR | 500 SAR | 500 SAR |
| 14 | 189 SAR | 189 SAR | 189 SAR |

The six policy_ref misses, with our own judgement:

| Case | Expected | Agent | Is the agent's clause reasonable? |
|---|---|---|---|
| 6: not delivered yet | RET-004.1 | RET-004.2 | Partly. Right policy, but the agent used the rule for an unknown delivery status, and this order is known to be shipped. |
| 7: 501 SAR | RET-005.1 | RET-001.2 | Partly. It explains why the return is eligible, not why a human must approve it. |
| 10: delivery date unknown | RET-007.1 | RET-004.2 | No. It covers an unknown delivery status, but this order is delivered and only the date is missing. |
| 11: damage unclear | RET-002.1 or RET-003.2 | RET-003.1 | Partly. Right policy, but it covers products known to be damaged, not unclear damage. |
| 15: no order number | RET-007.1 | RET-007.4 | No. It covers an order with several products, but here the order is unknown. |
| 16: product not named | RET-007.4 | RET-001.2 | No. It covers the 7-day window, not an unclear product. |

How to read these results:

- **The 100% is not an independent estimate.** The prompt was changed twice after seeing
  the run 1 errors, and then measured on the same 16 cases.
- **Only one full run was done, and answers vary.** With the same prompt, case 4 was
  escalated in the partial rerun and approved in the final run.
- **The citations got worse.** Case 13 is now a hit, but 6, 7 and 16 are new misses. A
  correct decision can also have a wrong explanation: in cases 6 and 10 the agent said
  the delivery status was unknown, but the order data had it.
- **One likely reason is the prompt.** It asks for a clause returned by `search_policy`,
  not necessarily the clause that decided the case. We have not tested this.

## Known limits

- **A failed first call leaves no ticket.** The agent creates the ticket in its first
  step. If the model fails before that, the customer's message is not saved. If it
  fails later, the ticket stays `open`.
- **GET may show a null reason or clause.** The database does not store the reason of an
  approved ticket or the clause of an escalated one. A held ticket has no clause if the
  agent did not send one. `POST /tickets` returns the agent's reason and clause.
- **The quantity rule is only in the prompt,** not in the policy files. The server only
  stops a refund of more units than were bought.
- **The policy_ref metric is strict.** It counts a reasonable clause as a miss if it is
  not in the expected list (run 1, case 13).
- **The score does not check amounts.** The report prints them, but they must be compared
  by hand.
- **The product condition comes from the customer's claim.** Nobody checks whether the
  product is really damaged or unopened.
- **The fixes were made on the same 16 cases** that measure them. A better score would
  not prove that the agent works on new cases.
- **The set is small, and answers can change between runs.** One case is worth 6.25 points.
- **The free tier of the model provider is limited.** A full run needs about 80 calls,
  and Groq's free tier allowed 100 per day for this model when we checked.
- **There is only one dummy dataset.** Real orders and messages would be more varied.

## Future work

- **Approve and reject endpoints with authentication.** They must accept only
  tickets with status `pending_approval`. An `escalated` ticket must never be
  approvable: it has no checked refund behind it. Until then the API has no login, so
  run it only on your own machine.
- **Save the customer's message before the agent runs,** so a failed model call never
  loses a request.
- **Check the refunded amount in the evaluation,** not only the decision.
