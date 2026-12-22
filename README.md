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

## Evaluate the agent

```bash
.venv/bin/python evaluate_agent.py --dry-run     # estimate the model calls
.venv/bin/python evaluate_agent.py --cases 1     # run one case
.venv/bin/python evaluate_agent.py               # run every case not saved yet
```

Finished cases are saved in `results.json`. Delete it when you change the model,
or old and new results will be mixed.

## Tests

```bash
.venv/bin/python -m pytest
```
