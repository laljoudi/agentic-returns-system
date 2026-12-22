# Agentic Returns Processing System

A demo agent that decides return requests for a fictional Saudi store. All data
is dummy data and refunds are simulated.

## Setup

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env              # skip this if you already have a .env
.venv/bin/python setup_db.py      # creates returns.db
.venv/bin/python -m rag.build_index
```

`GEMINI_API_KEY` is always needed, because policy search uses Gemini embeddings.
The agent's own model is chosen in `.env` with the `LLM_...` settings.

## Option 1: Groq

1. Create a key at https://console.groq.com/keys
2. Use the Groq block from `.env.example` in your `.env`.

Free limits per model (check https://console.groq.com/settings/limits): 10
requests per minute, 100 requests per day, 8,000 tokens per minute and 200,000
tokens per day. Keep `LLM_PAUSE_SECONDS=15` and use one worker.

## Option 2: Ollama (local)

1. Install the app from https://ollama.com/download
2. Quit the Ollama app from the menu bar, then start the server in its own
   terminal with a larger context. The default of 4,000 tokens is too small.

   ```bash
   OLLAMA_CONTEXT_LENGTH=8192 ollama serve
   ```

3. In another terminal, download a model once (3.3 GB):

   ```bash
   ollama pull qwen3.5:4b
   ```

4. Use the Ollama block from `.env.example` in your `.env`.

## Run the API

```bash
.venv/bin/uvicorn app.main:app
```

Send a return request. This calls the real model, and with `LLM_PAUSE_SECONDS=15`
the answer takes a minute or more:

```bash
curl -X POST http://127.0.0.1:8000/tickets \
  -H "Content-Type: application/json" \
  -d '{"order_id": 1004, "customer_message": "أريد إرجاع المنتج، لم أفتحه"}'
```

Show one ticket and its refund:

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

After a 503, a ticket that the agent already created stays `open`. If the agent
failed before its first step finished, there is no ticket yet. Nothing retries
automatically.

## Evaluate the agent

```bash
.venv/bin/python evaluate_agent.py --dry-run     # estimate the model calls
.venv/bin/python evaluate_agent.py --cases 1     # run one case
.venv/bin/python evaluate_agent.py               # run every case not saved yet
.venv/bin/python evaluate_agent.py --cases 7,13 --force   # run saved cases again
```

Finished cases are saved in `results.json`. `--force` saves to
`results_rerun.json` instead, so earlier results stay unchanged. Before a full
run with another model or prompt, rename `results.json` to start a new record.

## Evaluation results

**Run 1:** `openai/gpt-oss-120b` on Groq, 16 cases, one run
(`results_run1_before_fix.json`).

| Metric | Run 1 |
|---|---|
| Decision accuracy | 14/16 = 87.5% |
| Policy_ref hit rate | 12/16 = 75.0% |

### The two wrong decisions

Cases 7 (501 SAR) and 13 (700 SAR, damaged) expected `needs_approval`, but the
agent escalated. It understood that a human had to approve the refund. The system
prompt never said that `create_refund` itself holds refunds above 500 SAR, so the
agent chose `escalate_ticket`. No money was refunded in either case.

**Fix:** the prompt now says to call `create_refund` for every eligible return,
even above 500 SAR, and to escalate only undelivered orders and missing or unclear
facts. A second new rule says to refund only the quantity the customer asked for,
because of case 4 (see Limits). The policies, cases and server did not change. The
new prompt has not been measured yet.

### The four policy_ref misses

The score counts all four as misses. The last column is our own judgement.

| Case | Expected | Agent | Is the agent's clause reasonable? |
|---|---|---|---|
| 10: delivery date unknown | RET-007.1 | RET-001.1 | Partly. It explains why the date matters, but not that a missing date means escalation. |
| 11: damage unclear | RET-002.1 or RET-003.2 | RET-002.3 | No. It covers an unknown opened state, but the customer said it was opened. |
| 13: damaged, 700 SAR | RET-003.1 or RET-005.1 | RET-003.3 | Yes. It requires human approval above 500 SAR for damaged items. |
| 15: no order number | RET-007.1 | RET-007.4 | No. It covers an order with several products, but here the order is unknown. |

### Limits

- This is one run of a small set. One case is worth 6.25 points, and a model can
  answer differently next time.
- The fix was written after seeing the errors on these same cases. A better score
  on them would not prove that it works on new cases.
- The product condition comes only from the customer's claim. Nobody checks whether
  the product is really damaged or unopened.
- The scores do not check the refunded quantity. In run 1, case 4, the agent refunded
  2 units (240 SAR), but the case is about 1 unit (120 SAR). Check the amount in the
  saved reason by hand.

## Tests

```bash
.venv/bin/python -m pytest
```

## Future work

- **Approve and reject endpoints** for a human reviewer. They must accept only
  tickets with status `pending_approval`. A ticket marked `escalated` must never be
  approvable: it has no checked refund behind it, only a question for a human.
- **API-key authentication.** The API is open now, so run it only on your own machine.
