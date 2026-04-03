# =============================================================================
# pipeline.py — The RAG Chain (Retrieve → Augment → Generate)
# =============================================================================
# WHAT THIS FILE DOES: Orchestrates the complete RAG pipeline. Given a user
#   query, it: (1) retrieves relevant chunks from Pinecone, (2) builds a
#   structured prompt that includes those chunks as context, (3) calls GPT-4o-mini
#   in JSON mode to generate a structured response, (4) parses that JSON into
#   a validated MarketInsight Pydantic object.
# WHO IMPORTS THIS: app.py imports run_rag_pipeline() and calls it when the
#   user clicks the "Analyze" button.
# WHAT IT EXPORTS: run_rag_pipeline() — the single function app.py needs.
# =============================================================================

# --- What is RAG? ---
# Retrieval-Augmented Generation (RAG) solves the problem of LLM hallucination.
# Without RAG, if you ask GPT "How did Bitcoin react to the FTX collapse?",
# it might invent plausible-sounding but wrong numbers from its training data.
# With RAG:
#   1. RETRIEVE: Search your own database of real event text (Pinecone)
#   2. AUGMENT:  Add those real texts into the LLM's prompt as context
#   3. GENERATE: The LLM's answer is now grounded in actual source material
# The LLM becomes a structured reasoning engine over *your* verified data.

import json                   # Python's built-in JSON encoder/decoder
from typing import Tuple, List

from openai import OpenAI

from config import OPENAI_API_KEY, CHAT_MODEL
from models import MarketInsight, AssetMovement, RetrievedChunk
from retriever import query_pinecone

# Initialize the OpenAI client once at module import time
openai_client = OpenAI(api_key=OPENAI_API_KEY)


# =============================================================================
# Step 1: Build the context string from retrieved chunks
# =============================================================================

def build_context(chunks: List[RetrievedChunk]) -> str:
    """
    PROBLEM SOLVED: Converts a list of RetrievedChunk objects into a single
    formatted string that can be pasted into an LLM prompt. The LLM needs
    all the context in one block of text — it can't receive a Python list.

    PARAMETERS:
      chunks (List[RetrievedChunk]) — the chunks returned by query_pinecone()

    RETURNS:
      str — a formatted multi-line string with numbered source sections,
            ready to be embedded in the system/user prompt
    """
    if not chunks:
        return "No relevant context found in the database."

    context_parts = []

    # enumerate(chunks, start=1) yields (1, chunk0), (2, chunk1), ...
    # The start=1 argument makes the counter begin at 1 instead of 0
    # (so the prompt says "Source 1:", not "Source 0:")
    for i, chunk in enumerate(chunks, start=1):
        # Multi-line f-string: each line is part of one string expression.
        # \n is an escape sequence for a newline character.
        part = (
            f"--- Source {i} (similarity: {chunk.score:.3f}) ---\n"
            # ↑ {chunk.score:.3f} formats the float to 3 decimal places
            f"{chunk.text}\n"
        )
        context_parts.append(part)

    # "\n".join(list) concatenates list elements with "\n" between each pair.
    # This is more efficient than building a string with += in a loop.
    return "\n".join(context_parts)


# =============================================================================
# Step 2: Build the prompt for the LLM
# =============================================================================

def build_prompt(query: str, context: str) -> Tuple[str, str]:
    """
    PROBLEM SOLVED: Constructs the system message and user message that tell
    GPT-4o-mini (a) what role to play, (b) what data to use, and (c) exactly
    what JSON structure to return. The JSON schema in the system prompt is
    critical — it's what forces the LLM to produce structured output.

    PARAMETERS:
      query   (str) — the user's original question
      context (str) — the formatted retrieved chunks from build_context()

    RETURNS:
      Tuple[str, str] — (system_message, user_message)
      A Tuple is Python's immutable ordered collection. Tuple[str, str] means
      "a tuple of exactly two strings". We use a tuple here (not a list) to
      signal that the two items have distinct roles (system vs user), not
      that they're interchangeable.
    """
    system_message = """You are a market intelligence analyst specializing in macro economics and financial markets.

Your job is to analyze the provided market event context and answer the user's query with a structured analysis.

You MUST respond with valid JSON matching this exact schema:
{
  "event_summary": "2-3 sentence summary of the macro event and its market impact",
  "affected_assets": [
    {
      "asset": "Asset name (e.g. Bitcoin, S&P 500, Gold)",
      "direction": "up OR down OR sideways",
      "magnitude": "optional percentage or description, e.g. '-8.3%' or 'flat'"
    }
  ],
  "price_direction": "bullish OR bearish OR mixed",
  "confidence_score": 0.0,
  "reasoning": "Your chain-of-thought explanation of how you reached this conclusion"
}

Rules:
- confidence_score must be a float between 0.0 and 1.0
- direction values must be exactly: "up", "down", or "sideways"
- price_direction must be exactly: "bullish", "bearish", or "mixed"
- Base your answer ONLY on the provided context, not general knowledge
- If context is insufficient, set confidence_score below 0.5 and say so in reasoning
- Do not include any text outside the JSON object"""

    user_message = f"""CONTEXT (retrieved from market events database):
{context}

USER QUERY: {query}

Analyze the context above and respond with the JSON structure described in the system message."""

    return system_message, user_message


# =============================================================================
# Step 3: Call GPT-4o-mini and parse the structured response
# =============================================================================

def call_llm_structured(system_message: str, user_message: str) -> MarketInsight:
    """
    PROBLEM SOLVED: Calls GPT-4o-mini with JSON mode enabled to guarantee
    the response is parseable JSON, then validates and converts it into a
    MarketInsight Pydantic object.

    PARAMETERS:
      system_message (str) — instructions and JSON schema for the LLM
      user_message   (str) — the context + query for this specific request

    RETURNS:
      MarketInsight — a fully validated Pydantic object with all fields populated

    WHY JSON MODE?
      Without response_format={"type": "json_object"}, GPT might return:
        "Here is the analysis: ```json { ... } ```"
      That extra text breaks json.loads(). With JSON mode, the model is
      constrained to return ONLY valid JSON — no preamble, no markdown fences.
    """
    response = openai_client.chat.completions.create(
        model=CHAT_MODEL,       # "gpt-4o-mini"
        messages=[
            {"role": "system", "content": system_message},
            {"role": "user", "content": user_message},
        ],
        # response_format forces the model to output valid JSON.
        # This is a key reliability feature — without it, ~10% of responses
        # might include extra text that breaks json.loads().
        response_format={"type": "json_object"},
        temperature=0.1,
        # ↑ temperature controls "creativity" / randomness.
        #   0.0 = deterministic (same input → same output every time)
        #   1.0 = more varied/creative
        #   We use 0.1 for financial analysis — we want consistency and
        #   accuracy, not creativity. A small non-zero value avoids edge
        #   cases where temperature=0 can cause repetitive loops in some models.
    )

    # Extract the raw JSON string from the response
    raw_json = response.choices[0].message.content
    # ↑ response.choices is a list (there's one choice here since n=1 by default)
    #   .message is the assistant's reply
    #   .content is the string content of that message

    # Parse the JSON string into a Python dictionary.
    # json.loads() converts a JSON string → Python dict/list/etc.
    # json.dumps() does the reverse: Python dict → JSON string.
    try:
        data = json.loads(raw_json)
    except json.JSONDecodeError as e:
        # try/except catches errors at runtime without crashing the program.
        # json.JSONDecodeError is raised when the string isn't valid JSON.
        # "as e" binds the exception object to the name "e" so we can inspect it.
        raise ValueError(f"LLM returned invalid JSON: {e}\nRaw response: {raw_json[:200]}")

    # Convert nested "affected_assets" dicts into AssetMovement objects.
    # The LLM returns them as plain dicts; Pydantic needs AssetMovement instances.
    # data.get("affected_assets", []) safely gets the list, defaulting to []
    assets_data = data.get("affected_assets", [])
    asset_movements = [AssetMovement(**asset) for asset in assets_data]
    # ↑ AssetMovement(**asset) uses "double-star unpacking":
    #   If asset = {"asset": "Bitcoin", "direction": "down", "magnitude": "-15%"}
    #   then **asset unpacks to: asset="Bitcoin", direction="down", magnitude="-15%"
    #   This is equivalent to: AssetMovement(asset="Bitcoin", direction="down", magnitude="-15%")
    #   **kwargs (keyword arguments) is Python's way of passing a dict as named parameters.

    # Build the final MarketInsight object, replacing the raw list with typed objects
    insight = MarketInsight(
        event_summary=data.get("event_summary", "No summary available"),
        affected_assets=asset_movements,
        price_direction=data.get("price_direction", "mixed"),
        confidence_score=float(data.get("confidence_score", 0.5)),
        reasoning=data.get("reasoning", "No reasoning provided"),
    )
    # ↑ Pydantic's __init__ validates all fields here. If the LLM returned
    #   an invalid direction like "neutral", Pydantic raises a ValidationError
    #   with a clear message rather than silently storing bad data.

    return insight


# =============================================================================
# Main pipeline function — called by app.py
# =============================================================================

def run_rag_pipeline(query: str) -> Tuple[MarketInsight, List[RetrievedChunk]]:
    """
    PROBLEM SOLVED: This is the single entry point for the entire RAG chain.
    app.py calls this one function and gets back everything it needs to render
    the UI — the structured analysis AND the source chunks that produced it.

    PARAMETERS:
      query (str) — the user's natural-language question from the Streamlit UI

    RETURNS:
      Tuple[MarketInsight, List[RetrievedChunk]]
        - MarketInsight: the structured LLM analysis (for the main panel)
        - List[RetrievedChunk]: the raw retrieved chunks (for the sidebar)
      We return both so the UI can show not just the answer but also WHERE
      the answer came from — this is what makes RAG transparent and trustworthy.
    """
    print(f"\n{'='*50}")
    print(f"Running RAG pipeline for query: {query[:80]}")
    print(f"{'='*50}")

    # Stage 1: Retrieve relevant chunks from Pinecone
    print("\n[1/3] Retrieving relevant chunks from Pinecone...")
    chunks = query_pinecone(query)

    if not chunks:
        # If Pinecone returns nothing (empty index or no matches), return
        # a low-confidence fallback rather than crashing.
        fallback = MarketInsight(
            event_summary="No relevant events found in the database for this query.",
            affected_assets=[],
            price_direction="mixed",
            confidence_score=0.1,
            reasoning="The Pinecone index returned no matching chunks. "
                      "Ensure ingest.py has been run to populate the database.",
        )
        return fallback, []

    # Stage 2: Build the prompt
    print("\n[2/3] Building LLM prompt with retrieved context...")
    context = build_context(chunks)
    system_message, user_message = build_prompt(query, context)

    # Stage 3: Call GPT-4o-mini and parse the response
    print("\n[3/3] Calling GPT-4o-mini for structured analysis...")
    insight = call_llm_structured(system_message, user_message)

    print(f"\nPipeline complete. Confidence: {insight.confidence_score:.0%}")
    return insight, chunks
