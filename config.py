# =============================================================================
# config.py — Configuration & Secret Management
# =============================================================================
# WHAT THIS FILE DOES: Loads your API keys and settings from a .env file
#   so they never appear as plain text in your source code.
# WHO IMPORTS THIS: ingest.py, retriever.py, and pipeline.py all import
#   the constants defined at the bottom of this file.
# WHAT IT EXPORTS: OPENAI_API_KEY, PINECONE_API_KEY, PINECONE_INDEX_NAME,
#   PINECONE_ENVIRONMENT, EMBEDDING_MODEL, CHAT_MODEL
# =============================================================================

# --- Why we never hardcode secrets in source code ---
# If you write `API_KEY = "sk-abc123"` directly in a Python file and push
# to GitHub, that secret is now public forever (even if you delete it later,
# git history preserves it). The pattern here is: store secrets in a .env
# file (which is listed in .gitignore), and load them at runtime.

import os                   # os is a built-in Python module for interacting with the operating system
                            # os.environ is a dictionary-like object containing all environment variables

from dotenv import load_dotenv  # python-dotenv reads a .env file and injects its contents
                                # into os.environ so your code can access them via os.getenv()

# load_dotenv() scans for a file named ".env" in the current directory (and
# parent directories) and populates os.environ with its KEY=VALUE pairs.
# Call this ONCE, at the top of the entry point, before any os.getenv() calls.
load_dotenv()


# =============================================================================
# Helper function to fetch a required environment variable
# =============================================================================

def get_required_env(key: str) -> str:
    """
    PROBLEM SOLVED: os.getenv() returns None silently if a key is missing,
      which causes a confusing error later. This function fails fast with a
      clear message telling you exactly which key is missing.

    PARAMETERS:
      key (str) — the name of the environment variable to look up,
                  e.g. "OPENAI_API_KEY"

    RETURNS:
      str — the value of that environment variable

    RAISES:
      ValueError — immediately if the key is not set, before any API call
                   is attempted (better than getting a cryptic auth error)
    """
    # os.environ.get(key) returns None if the key doesn't exist,
    # which is different from os.environ[key] which raises a KeyError.
    value = os.environ.get(key)

    # "not value" is True for both None (key missing) and "" (key set but empty)
    if not value:
        # f-strings (f"...") let you embed Python expressions inside curly braces {}.
        # This is the modern alternative to "Key " + key + " not set".
        raise ValueError(f"Required environment variable '{key}' is not set. "
                         f"Copy .env.example to .env and fill in your keys.")
    return value


# =============================================================================
# Public constants — imported by other modules
# =============================================================================
# By convention, module-level constants in Python are written in ALL_CAPS.
# These are loaded once when config.py is first imported; if a key is missing,
# the program exits immediately with a helpful error message.

OPENAI_API_KEY: str = get_required_env("OPENAI_API_KEY")
# ↑ The : str after the variable name is a "type annotation" — it documents
#   that this variable holds a string. Python doesn't enforce this at runtime,
#   but it helps you and your IDE understand the code.

PINECONE_API_KEY: str = get_required_env("PINECONE_API_KEY")

PINECONE_INDEX_NAME: str = os.environ.get("PINECONE_INDEX_NAME", "market-events")
# ↑ Here we use os.environ.get(key, default) — the second argument is a
#   default value returned when the key is absent. PINECONE_INDEX_NAME is
#   optional; if you don't set it, it defaults to "market-events".

PINECONE_ENVIRONMENT: str = os.environ.get("PINECONE_ENVIRONMENT", "us-east-1")

# --- Model constants (no secrets, just configuration) ---
EMBEDDING_MODEL: str = "text-embedding-3-small"
# ↑ OpenAI's text-embedding-3-small produces 1536-dimensional vectors.
#   "1536-dimensional" means each piece of text becomes a list of 1536 numbers.
#   Each number represents a feature of the text's semantic meaning.

CHAT_MODEL: str = "gpt-4o-mini"
# ↑ The LLM we'll call to synthesize retrieved chunks into a structured answer.
#   gpt-4o-mini is fast and cheap while still understanding complex financial text.

EMBEDDING_DIMENSION: int = 1536
# ↑ Must match the dimension you set when creating your Pinecone index.
#   If you switch embedding models, update both this constant and your index.

TOP_K_RESULTS: int = 3
# ↑ How many chunks to retrieve from Pinecone per query. 3 is a good default —
#   enough context for the LLM without overwhelming the prompt.
