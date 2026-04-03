# =============================================================================
# models.py — Pydantic Data Models (Structured Types for the Entire System)
# =============================================================================
# WHAT THIS FILE DOES: Defines the shape of every data object in the system
#   using Pydantic. Think of these as "typed contracts" — if you try to create
#   a MarketInsight with a confidence_score of "high" instead of 0.85, Pydantic
#   will raise a clear validation error immediately.
# WHO IMPORTS THIS: pipeline.py uses MarketInsight to parse LLM output.
#   retriever.py uses RetrievedChunk to wrap Pinecone results.
#   app.py imports both to render the UI.
# WHAT IT EXPORTS: MarketQuery, AssetMovement, MarketInsight, RetrievedChunk
# =============================================================================

# --- What is Pydantic? ---
# Pydantic is a library that turns Python dataclass-like definitions into
# self-validating objects. When you do `MarketInsight(**data)`, Pydantic:
#   1. Checks every field matches its declared type
#   2. Converts compatible types (e.g., "0.85" string → 0.85 float)
#   3. Raises a ValidationError with a helpful message if anything is wrong
# This matters here because we're parsing JSON from an LLM, which might
# return unexpected formats.

from typing import List, Optional
# ↑ Python's "typing" module provides type-hint building blocks:
#   List[X]     — a list where every element is of type X
#   Optional[X] — either a value of type X, or None (i.e., the field may be absent)
#   These are purely for documentation/editor tooling; Python doesn't enforce them.

from pydantic import BaseModel, Field, field_validator
# ↑ BaseModel  — the base class all our models inherit from
#   Field       — lets you add metadata: default values, descriptions, constraints
#   field_validator — a decorator for writing custom validation logic on a field


# =============================================================================
# Model 1: MarketQuery
# Represents the raw question a user types into the UI
# =============================================================================

class MarketQuery(BaseModel):
    """
    PROBLEM SOLVED: Wraps the user's raw query string so it can be
    validated and passed through the pipeline as a typed object rather
    than a bare string.

    FIELDS:
      query (str) — the user's natural-language market question
    """
    # Field(...) means this field is required — no default value.
    # The "..." (Ellipsis) is Python syntax meaning "required".
    # description= is metadata for documentation and LLM tool schemas.
    query: str = Field(..., description="Natural-language market intelligence question")

    @field_validator("query")
    # ↑ @field_validator is a "decorator" — it wraps the function below it,
    #   telling Pydantic: "run this function whenever the 'query' field is set."
    #   Decorators are Python's way of modifying a function's behavior at definition time.
    @classmethod
    # ↑ @classmethod means this method receives the class itself (cls) as its
    #   first argument instead of an instance (self). Pydantic requires this
    #   for field validators.
    def query_must_not_be_empty(cls, v: str) -> str:
        """Reject blank or whitespace-only queries before they hit the API."""
        # v.strip() removes leading/trailing whitespace.
        # "not v.strip()" is True if the result is an empty string "".
        if not v.strip():
            raise ValueError("Query cannot be empty or whitespace only.")
        return v  # Always return the (possibly transformed) value from a validator


# =============================================================================
# Model 2: AssetMovement
# Represents how a single asset (e.g. BTC, S&P 500) moved during an event
# =============================================================================

class AssetMovement(BaseModel):
    """
    PROBLEM SOLVED: Structures a single asset's price reaction so the UI
    can iterate over a list of them and render each as a formatted row.

    FIELDS:
      asset     (str)           — asset name, e.g. "Bitcoin", "S&P 500", "Gold"
      direction (str)           — "up", "down", or "sideways"
      magnitude (Optional[str]) — optional size of move, e.g. "-8.3%" or "flat"
    """
    asset: str = Field(..., description="Name of the financial asset")
    direction: str = Field(..., description="Price direction: 'up', 'down', or 'sideways'")
    magnitude: Optional[str] = Field(None, description="Size of price move, e.g. '-8.3%'")
    # ↑ Optional[str] with a default of None means: if the LLM doesn't include
    #   a magnitude, the field just becomes None instead of raising an error.

    @field_validator("direction")
    @classmethod
    def direction_must_be_valid(cls, v: str) -> str:
        """Ensure direction is one of the three allowed values."""
        # .lower() converts to lowercase so "Up", "UP", "up" all pass.
        normalized = v.lower()
        allowed = {"up", "down", "sideways"}
        # "not in" checks set membership — O(1) lookup, faster than a list.
        if normalized not in allowed:
            raise ValueError(f"direction must be one of {allowed}, got '{v}'")
        return normalized  # Store the normalized (lowercase) version


# =============================================================================
# Model 3: MarketInsight
# The main structured output from the RAG pipeline — what the LLM produces
# =============================================================================

class MarketInsight(BaseModel):
    """
    PROBLEM SOLVED: Gives the LLM's response a firm structure so the
    Streamlit UI can render each part independently (summary as a paragraph,
    assets as a table, confidence as a metric widget, etc.) rather than
    parsing unstructured text.

    FIELDS:
      event_summary    (str)               — 2-3 sentence synthesis of the event
      affected_assets  (List[AssetMovement]) — list of asset movements
      price_direction  (str)               — overall market direction
      confidence_score (float)             — 0.0 to 1.0, how confident the LLM is
      reasoning        (str)               — LLM's chain-of-thought explanation
    """
    event_summary: str = Field(
        ...,
        description="2-3 sentence summary of the macro event and its market impact"
    )

    affected_assets: List[AssetMovement] = Field(
        ...,
        description="List of assets and their price movements"
    )
    # ↑ List[AssetMovement] means: a Python list where every element is an
    #   AssetMovement object. Pydantic will recursively validate each element.

    price_direction: str = Field(
        ...,
        description="Overall market direction: 'bullish', 'bearish', or 'mixed'"
    )

    confidence_score: float = Field(
        ...,
        ge=0.0,   # ge = "greater than or equal to" — Pydantic constraint
        le=1.0,   # le = "less than or equal to"
        description="Confidence in this analysis, from 0.0 (uncertain) to 1.0 (certain)"
    )

    reasoning: str = Field(
        ...,
        description="Explanation of the reasoning behind this analysis"
    )

    @field_validator("price_direction")
    @classmethod
    def direction_must_be_valid(cls, v: str) -> str:
        """Ensure overall price direction is one of three allowed values."""
        normalized = v.lower()
        allowed = {"bullish", "bearish", "mixed"}
        if normalized not in allowed:
            raise ValueError(f"price_direction must be one of {allowed}, got '{v}'")
        return normalized


# =============================================================================
# Model 4: RetrievedChunk
# Wraps a single result returned from Pinecone's vector search
# =============================================================================

class RetrievedChunk(BaseModel):
    """
    PROBLEM SOLVED: Packages a Pinecone result (raw text + similarity score +
    source label) into a typed object so retriever.py and app.py share a
    common interface without passing raw dictionaries around.

    FIELDS:
      text   (str)   — the raw text of the retrieved chunk
      score  (float) — cosine similarity score from Pinecone, 0.0 to 1.0
      source (str)   — identifier for where this chunk came from
      chunk_id (str) — the unique vector ID in Pinecone
    """
    text: str = Field(..., description="Raw text content of the retrieved document chunk")
    score: float = Field(..., description="Cosine similarity score from Pinecone (0-1)")
    source: str = Field(default="sample_events.txt", description="Source document name")
    chunk_id: str = Field(default="", description="Pinecone vector ID for this chunk")
