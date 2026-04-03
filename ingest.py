# =============================================================================
# ingest.py — Document Ingestion Pipeline (Load → Chunk → Embed → Store)
# =============================================================================
# WHAT THIS FILE DOES: Reads a text file of macro events, splits it into
#   overlapping chunks, converts each chunk into a 1536-dimension vector via
#   OpenAI's embedding API, then uploads those vectors to Pinecone so they
#   can be searched by meaning later.
# WHO IMPORTS THIS: Nothing imports this file. You run it directly:
#   `python ingest.py`
# WHAT IT EXPORTS: This script is standalone. It writes to Pinecone.
#   retriever.py later reads from that same Pinecone index.
# =============================================================================

# --- The Big Picture of Embeddings ---
# An "embedding" converts text into a list of numbers (a vector). Similar
# texts produce similar vectors. This lets us search by meaning rather than
# by keyword. For example, "Fed raises rates" and "central bank hikes borrowing
# costs" will have similar vectors even though they share no words.
# We store these vectors in Pinecone, which is a database purpose-built for
# fast nearest-neighbor search across millions of vectors.

import os
import time                   # Used to add brief pauses between API calls to avoid rate limits
from typing import List, Tuple

from openai import OpenAI     # The official OpenAI Python SDK — wraps their HTTP API
from pinecone import Pinecone, ServerlessSpec
# ↑ Pinecone — the client class that connects to Pinecone's API
#   ServerlessSpec — tells Pinecone to create a "serverless" index (pay-per-query,
#   no dedicated infrastructure needed), which is cheaper for small projects

from config import (
    OPENAI_API_KEY,
    PINECONE_API_KEY,
    PINECONE_INDEX_NAME,
    PINECONE_ENVIRONMENT,
    EMBEDDING_MODEL,
    EMBEDDING_DIMENSION,
)
# ↑ This "from X import (...)" syntax imports specific names from config.py
#   into the current module's namespace. The parentheses allow multi-line imports.

# Initialize the OpenAI client once at module load time.
# Passing api_key= explicitly is cleaner than relying on the OPENAI_API_KEY
# environment variable being set at a global level.
openai_client = OpenAI(api_key=OPENAI_API_KEY)


# =============================================================================
# Step 1: Load the raw text file
# =============================================================================

def load_text(filepath: str) -> str:
    """
    PROBLEM SOLVED: Reads the entire contents of a text file into a single
    Python string so downstream functions can work with it in memory.

    PARAMETERS:
      filepath (str) — path to the .txt file, e.g. "data/sample_events.txt"

    RETURNS:
      str — the complete file contents as one big string
    """
    # "with open(...) as f:" is a "context manager" — Python guarantees the
    # file will be closed when the with-block exits, even if an exception occurs.
    # This prevents file descriptor leaks (running out of open file handles).
    with open(filepath, "r", encoding="utf-8") as f:
        # ↑ encoding="utf-8" explicitly declares the character encoding.
        #   Without it, Python uses the system default, which differs between
        #   Windows (cp1252) and Mac/Linux (utf-8), causing subtle bugs.
        content = f.read()  # .read() loads the whole file into one string
    print(f"Loaded {len(content):,} characters from {filepath}")
    # ↑ len(content) counts the number of characters.
    #   The :, format specifier adds thousands separators (e.g. 12,345 not 12345)
    return content


# =============================================================================
# Step 2: Split the text into overlapping chunks
# =============================================================================

def chunk_text(
    text: str,
    chunk_size: int = 500,
    overlap: int = 50
) -> List[str]:
    """
    PROBLEM SOLVED: LLMs and embedding models have token limits. A long document
    must be split into smaller pieces (chunks) before embedding. Overlap ensures
    that a sentence split across two chunks still gets embedded in at least one
    complete form — without overlap, a key fact at the boundary of a chunk might
    lose its context.

    PARAMETERS:
      text       (str) — the full document text to split
      chunk_size (int) — maximum number of characters per chunk (default: 500)
      overlap    (int) — how many characters from the end of one chunk to
                         repeat at the start of the next (default: 50)

    RETURNS:
      List[str] — a list of text chunks, each at most chunk_size characters long

    EXAMPLE with chunk_size=10, overlap=3, text="ABCDEFGHIJKLMNOP":
      Chunk 1: ABCDEFGHIJ  (positions 0-9)
      Chunk 2: HIJKLMNOP   (positions 7-16, "HIJ" is the overlap from chunk 1)
    """
    chunks = []  # Start with an empty list; we'll .append() to it in the loop

    # range(start, stop, step) generates integers: start, start+step, start+2*step, ...
    # Here: start=0, stop=len(text), step=(chunk_size - overlap)
    # Each iteration, i advances by (chunk_size - overlap) characters.
    # This creates the sliding window effect.
    for i in range(0, len(text), chunk_size - overlap):
        # text[i : i + chunk_size] is "slice syntax":
        #   text[start : end] extracts characters from index start up to (not including) end.
        #   If i+chunk_size > len(text), Python automatically clips at the end — no IndexError.
        chunk = text[i : i + chunk_size]

        # .strip() removes leading/trailing whitespace.
        # We skip empty or whitespace-only chunks that might appear at the end.
        if chunk.strip():
            chunks.append(chunk)

    print(f"Split text into {len(chunks)} chunks "
          f"(chunk_size={chunk_size}, overlap={overlap})")
    return chunks


# =============================================================================
# Step 3: Embed each chunk using OpenAI's API
# =============================================================================

def embed_chunks(chunks: List[str]) -> List[List[float]]:
    """
    PROBLEM SOLVED: Converts each text chunk into a 1536-dimensional vector
    by calling OpenAI's embedding API. These vectors capture the semantic
    meaning of the text as a point in high-dimensional space — chunks with
    similar meanings end up close together.

    PARAMETERS:
      chunks (List[str]) — list of text strings to embed

    RETURNS:
      List[List[float]] — a list of embeddings, where each embedding is a list
                          of 1536 floating-point numbers. The order matches the
                          input: embeddings[i] corresponds to chunks[i].

    WHAT HAPPENS INTERNALLY:
      Each call to openai_client.embeddings.create() sends an HTTP POST request
      to https://api.openai.com/v1/embeddings with the text as a JSON payload.
      OpenAI's servers run the text through a neural network and return a JSON
      response containing the 1536-number vector. We pay per 1000 tokens processed.
    """
    all_embeddings = []

    # We process in batches of 100 to stay within OpenAI's request size limits.
    # range(0, len(chunks), 100) generates: 0, 100, 200, 300, ...
    batch_size = 100
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]  # Slice out the current batch

        # openai_client.embeddings.create() is the HTTP call to OpenAI's API.
        # input= accepts either a single string or a list of strings.
        # Sending a list is more efficient than one-at-a-time calls.
        response = openai_client.embeddings.create(
            input=batch,
            model=EMBEDDING_MODEL,  # "text-embedding-3-small" → 1536 dimensions
        )

        # response.data is a list of Embedding objects (one per input string).
        # Each Embedding object has a .embedding attribute — the actual list of floats.
        batch_embeddings = [item.embedding for item in response.data]
        # ↑ This is a "list comprehension" — a compact way to build a list by
        #   transforming each element of an iterable:
        #   [transform(item) for item in iterable]
        #   is equivalent to:
        #   result = []
        #   for item in response.data:
        #       result.append(item.embedding)

        all_embeddings.extend(batch_embeddings)
        # ↑ .extend() adds all elements from batch_embeddings into all_embeddings.
        #   (vs .append() which would add the entire list as a single nested element)

        print(f"  Embedded batch {i // batch_size + 1}: "
              f"{len(batch)} chunks → {len(batch_embeddings)} vectors")

        # Brief pause to avoid hitting OpenAI's rate limit (requests per minute)
        if i + batch_size < len(chunks):
            time.sleep(0.5)  # 500ms pause between batches

    print(f"Total embeddings created: {len(all_embeddings)} "
          f"(each is {len(all_embeddings[0])} dimensions)")
    return all_embeddings


# =============================================================================
# Step 4: Upsert vectors into Pinecone
# =============================================================================

def upsert_to_pinecone(
    chunks: List[str],
    embeddings: List[List[float]],
    index_name: str = PINECONE_INDEX_NAME,
) -> int:
    """
    PROBLEM SOLVED: Stores the (vector, metadata) pairs in Pinecone so that
    future queries can retrieve the most semantically similar chunks. We also
    store the original text as metadata so we can display it in the UI.

    PARAMETERS:
      chunks     (List[str])        — the original text chunks (stored as metadata)
      embeddings (List[List[float]])— the corresponding embedding vectors
      index_name (str)              — name of the Pinecone index to upsert into

    RETURNS:
      int — number of vectors successfully upserted
    """
    # Initialize the Pinecone client
    pc = Pinecone(api_key=PINECONE_API_KEY)

    # Check if the index already exists; create it if not.
    # pc.list_indexes().names() returns a list of existing index names.
    existing_indexes = [idx.name for idx in pc.list_indexes()]

    if index_name not in existing_indexes:
        print(f"Index '{index_name}' not found. Creating it...")
        pc.create_index(
            name=index_name,
            dimension=EMBEDDING_DIMENSION,  # Must match the embedding model's output size
            metric="cosine",
            # ↑ "cosine" similarity measures the angle between two vectors.
            #   Cosine = 1.0 means identical direction (very similar meaning).
            #   Cosine = 0.0 means perpendicular (unrelated meaning).
            spec=ServerlessSpec(
                cloud="aws",          # Pinecone's serverless runs on AWS
                region=PINECONE_ENVIRONMENT,  # e.g. "us-east-1"
            )
        )
        # Wait for the index to become ready before upserting
        print("Waiting for index to initialize...")
        time.sleep(10)
    else:
        print(f"Index '{index_name}' already exists. Upserting into it.")

    # Connect to the index
    index = pc.Index(index_name)

    # Build the list of (id, vector, metadata) tuples to upsert.
    # Pinecone requires each vector to have a unique string ID.
    # zip(A, B) pairs elements: [(A[0],B[0]), (A[1],B[1]), ...]
    # enumerate(iterable) wraps an iterable to also yield the index:
    #   [(0, item0), (1, item1), ...] — so we get both position and value.
    vectors_to_upsert = []
    for idx, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
        # ↑ zip(chunks, embeddings) pairs each chunk with its embedding.
        #   enumerate(...) adds the position counter idx.
        #   The inner (chunk, embedding) is "tuple unpacking" — Python
        #   automatically assigns the two elements of each zip pair.
        vectors_to_upsert.append({
            "id": f"chunk-{idx:04d}",
            # ↑ f"chunk-{idx:04d}" formats idx as a 4-digit zero-padded number:
            #   idx=0 → "chunk-0000", idx=42 → "chunk-0042"
            #   This ensures IDs sort correctly as strings.
            "values": embedding,           # The actual 1536-float vector
            "metadata": {
                "text": chunk,            # Store original text for display in UI
                "source": "sample_events.txt",
                "chunk_index": idx,        # Position in the original document
            }
        })

    # Upsert in batches of 100 (Pinecone's recommended batch size)
    batch_size = 100
    total_upserted = 0
    for i in range(0, len(vectors_to_upsert), batch_size):
        batch = vectors_to_upsert[i : i + batch_size]
        index.upsert(vectors=batch)
        total_upserted += len(batch)
        print(f"  Upserted batch {i // batch_size + 1}: {len(batch)} vectors")

    print(f"\nDone! Total vectors in Pinecone: {total_upserted}")
    return total_upserted


# =============================================================================
# Main orchestration — runs when you execute `python ingest.py`
# =============================================================================

def main():
    """
    PROBLEM SOLVED: Ties all four steps together in the correct order.
    This function is the "entry point" for the ingestion script.
    """
    print("=" * 60)
    print("Market Intelligence System — Document Ingestion")
    print("=" * 60)

    # Step 1: Locate and load the sample data file.
    # os.path.dirname(__file__) gives the directory containing this script.
    # os.path.join builds a cross-platform path (uses / on Mac, \ on Windows).
    script_dir = os.path.dirname(__file__)  # e.g. "/path/to/market-intelligence-system"
    data_path = os.path.join(script_dir, "data", "sample_events.txt")

    print(f"\n[1/4] Loading text from: {data_path}")
    raw_text = load_text(data_path)

    # Step 2: Chunk the document
    print("\n[2/4] Chunking text...")
    chunks = chunk_text(raw_text, chunk_size=500, overlap=50)

    # Step 3: Embed all chunks
    print("\n[3/4] Embedding chunks with OpenAI...")
    embeddings = embed_chunks(chunks)

    # Step 4: Store in Pinecone
    print("\n[4/4] Upserting to Pinecone...")
    count = upsert_to_pinecone(chunks, embeddings)

    print("\n" + "=" * 60)
    print(f"Ingestion complete! {count} vectors stored in Pinecone index '{PINECONE_INDEX_NAME}'")
    print("You can now run the app: streamlit run app.py")
    print("=" * 60)


# --- The __name__ == "__main__" pattern ---
# When Python runs a file directly (python ingest.py), it sets __name__ = "__main__".
# When another file imports this module (from ingest import chunk_text), it sets
# __name__ = "ingest" and the block below does NOT run.
# This pattern lets a file serve both as a runnable script AND an importable module.
if __name__ == "__main__":
    main()
