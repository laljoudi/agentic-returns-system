import os
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from google import genai
from google.genai import types

POLICIES_DIR = "policies"
CHROMA_DIR = "chroma_db"
COLLECTION = "policies"
MODEL = "gemini-embedding-2"
DIMENSION = 768


# Read one policy file and return a list with one dictionary per clause.
def read_clauses(path):
    # A policy file looks like: --- fields --- clauses
    _, header, body = path.read_text(encoding="utf-8").split("---", 2)

    fields = {}  # policy_id, title, effective_date, status
    for line in header.strip().splitlines():
        name, value = line.split(": ", 1)
        fields[name] = value.strip('"')

    clauses = []
    for line in body.splitlines():
        if line == "" or line.startswith("#"):
            continue
        # A clause line looks like: RET-001.2 — text
        ref, dash, text = line.partition(" — ")
        if dash == "" or not ref.startswith(fields["policy_id"] + "."):
            raise ValueError(f"Bad clause line in {path.name}: {line}")
        clause_number = int(ref.split(".")[1])
        # **fields copies the policy's fields into each clause's metadata.
        metadata = {**fields, "clause_number": clause_number}
        clauses.append({"ref": ref, "text": text, "metadata": metadata})
    return clauses


# Send texts to Gemini and return one vector (a list of 768 numbers) per text.
def embed(texts):
    load_dotenv()  # reads .env
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is missing. Add it to .env")

    # Keep the client in a variable: a temporary one closes before it sends.
    client = genai.Client(api_key=api_key)
    response = client.models.embed_content(
        model=MODEL,
        # One Content per text, otherwise Gemini merges all texts into one vector.
        contents=[types.Content(parts=[types.Part(text=text)]) for text in texts],
        config=types.EmbedContentConfig(output_dimensionality=DIMENSION),
    )
    return [embedding.values for embedding in response.embeddings]


# Read all policies, embed every clause, and save everything in ChromaDB.
def build_index():
    clauses = []
    for path in Path(POLICIES_DIR).glob("*.md"):
        clauses.extend(read_clauses(path))

    # Gemini's documented format for a text that will be searched.
    vectors = embed([f"title: {c['metadata']['title']} | text: {c['text']}" for c in clauses])

    # Start from an empty collection on every run, so no old clauses remain.
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    if COLLECTION in [collection.name for collection in client.list_collections()]:
        client.delete_collection(COLLECTION)
    # Cosine distance compares the direction of two vectors (their meaning).
    collection = client.create_collection(
        COLLECTION, configuration={"hnsw": {"space": "cosine"}}
    )
    collection.add(
        ids=[c["ref"] for c in clauses],
        embeddings=vectors,
        documents=[c["text"] for c in clauses],
        metadatas=[c["metadata"] for c in clauses],
    )
    print(f"Indexed {len(clauses)} clauses")


# Run only when started with: python -m rag.build_index
if __name__ == "__main__":
    build_index()
