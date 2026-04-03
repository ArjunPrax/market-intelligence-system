# =============================================================================
# retriever.py — Semantic Search Against Pinecone
# =============================================================================
# WHAT THIS FILE DOES: Takes a user's query string, converts it to an embedding
#   vector using the same OpenAI model used during ingestion, then searches
#   Pinecone for the top-k most semantically similar chunks. Returns those
#   chunks as structured RetrievedChunk objects.
# WHO IMPORTS THIS: pipeline.py imports query_pinecone() and calls it as the
#   first step of the RAG chain.
# WHAT IT EXPORTS: query_pinecone() — the main function used by the pipeline.
# =============================================================================

# --- Why the query embedding must use the SAME model as ingestion ---
# Vectors from different embedding models live in completely different spaces.
# Searching a Pinecone index that was populated with text-embedding-3-small
# vectors using a query vector from a different model would return garbage.
# Both ingest.py and retriever.py use EMBEDDING_MODEL from config.py to
# guarantee they always agree on which model to use.

from typing import List

from openai import OpenAI
from pinecone import Pinecone

from config import (
    OPENAI_API_KEY,
    PINECONE_API_KEY,
    PINECONE_INDEX_NAME,
    EMBEDDING_MODEL,
    TOP_K_RESULTS,
)
from models import RetrievedChunk
# ↑ We import RetrievedChunk from models.py so this function's return type
#   is a structured object that app.py and pipeline.py can rely on.

# Module-level clients (initialized once when this file is first imported)
# Creating a new client per call would be wasteful — each client initialization
# sets up an HTTP connection pool. One client shared across calls is standard.
openai_client = OpenAI(api_key=OPENAI_API_KEY)
pinecone_client = Pinecone(api_key=PINECONE_API_KEY)


# =============================================================================
# Helper: Get a handle to the Pinecone index
# =============================================================================

def get_pinecone_index(index_name: str = PINECONE_INDEX_NAME):
    """
    PROBLEM SOLVED: Returns a connected Pinecone index object ready to query.
    Wraps the connection call so the rest of the code doesn't need to know
    the Pinecone client API details.

    PARAMETERS:
      index_name (str) — the name of the Pinecone index to connect to.
                         Defaults to PINECONE_INDEX_NAME from config.py.

    RETURNS:
      pinecone.Index — a Pinecone index object with .query(), .upsert(), etc.
    """
    return pinecone_client.Index(index_name)
    # ↑ .Index() doesn't make a network call — it just creates a local object
    #   that knows which index to target. The actual network call happens
    #   when you call .query() or .upsert() on this object.


# =============================================================================
# Helper: Embed a single query string
# =============================================================================

def embed_query(query: str) -> List[float]:
    """
    PROBLEM SOLVED: Converts the user's question into the same kind of
    1536-dimensional vector used to embed the stored documents. This is
    necessary because Pinecone's similarity search compares vectors —
    both the stored vectors and the query vector must be in the same space.

    PARAMETERS:
      query (str) — the user's natural-language question, e.g.
                    "How did Bitcoin react to Fed rate hikes in 2023?"

    RETURNS:
      List[float] — a single embedding vector (list of 1536 floats)

    NOTE: This is nearly identical to embed_chunks() in ingest.py, but
    handles a single string (not a batch). Querying one string at a time
    is fine — latency matters more than throughput here.
    """
    response = openai_client.embeddings.create(
        input=query,    # A single string (not a list)
        model=EMBEDDING_MODEL,
    )
    # response.data is a list even for a single input.
    # response.data[0] gets the first (and only) Embedding object.
    # .embedding is the actual list of floats.
    return response.data[0].embedding


# =============================================================================
# Main function: Retrieve the top-k most relevant chunks
# =============================================================================

def query_pinecone(
    query: str,
    top_k: int = TOP_K_RESULTS,
    index_name: str = PINECONE_INDEX_NAME,
) -> List[RetrievedChunk]:
    """
    PROBLEM SOLVED: Given a user question, finds the most semantically
    relevant document chunks stored in Pinecone. This is the "Retrieval" in
    Retrieval-Augmented Generation (RAG) — the core of why our answers are
    grounded in real event data rather than LLM hallucinations.

    PARAMETERS:
      query      (str) — the user's natural-language question
      top_k      (int) — number of results to return (default: TOP_K_RESULTS=3)
      index_name (str) — Pinecone index to search

    RETURNS:
      List[RetrievedChunk] — the top-k most similar chunks, sorted by
                             similarity score descending (best match first)

    HOW PINECONE SIMILARITY SEARCH WORKS:
      1. Your query vector is compared against all stored vectors using
         approximate nearest-neighbor (ANN) search.
      2. Pinecone returns the top_k vectors whose cosine similarity to the
         query vector is highest.
      3. cosine_similarity = 1.0 → identical meaning
         cosine_similarity = 0.0 → completely unrelated
      This search happens in milliseconds even across millions of vectors.
    """
    print(f"Querying Pinecone for: '{query[:60]}...' " if len(query) > 60 else f"Querying: '{query}'")

    # Step 1: Embed the query using OpenAI
    query_vector = embed_query(query)

    # Step 2: Connect to Pinecone and run the similarity search
    index = get_pinecone_index(index_name)

    # index.query() performs the vector similarity search.
    # include_metadata=True tells Pinecone to return the stored metadata
    # (including the original text) alongside each result.
    # Without this, you'd only get IDs and scores — no actual text.
    results = index.query(
        vector=query_vector,
        top_k=top_k,
        include_metadata=True,
    )

    # Step 3: Convert raw Pinecone results into typed RetrievedChunk objects.
    # results.matches is a list of Match objects. Each Match has:
    #   .id       — the vector's unique string ID (e.g. "chunk-0042")
    #   .score    — cosine similarity score (float between 0 and 1)
    #   .metadata — the dict we stored during upsert (contains "text", "source", etc.)
    chunks: List[RetrievedChunk] = []

    for match in results.matches:
        # .get() safely retrieves a key from a dict, returning a default if missing.
        # match.metadata is a dict, so we use .get() rather than [] indexing
        # to avoid a KeyError if a chunk was stored without that metadata field.
        text = match.metadata.get("text", "")
        source = match.metadata.get("source", "unknown")

        chunk = RetrievedChunk(
            text=text,
            score=round(match.score, 4),  # Round to 4 decimal places for display
            source=source,
            chunk_id=match.id,
        )
        chunks.append(chunk)

    print(f"Retrieved {len(chunks)} chunks. "
          f"Top score: {chunks[0].score if chunks else 'N/A'}")

    return chunks
