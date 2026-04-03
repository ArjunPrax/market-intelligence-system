# =============================================================================
# app.py — Streamlit Frontend (The User Interface)
# =============================================================================
# WHAT THIS FILE DOES: Renders the entire web UI for the Market Intelligence
#   System. Takes user queries, triggers the RAG pipeline, and displays the
#   structured results in a clean card layout with a sidebar showing sources.
# WHO IMPORTS THIS: Nothing imports this file. Streamlit runs it directly:
#   `streamlit run app.py`
# WHAT IT IMPORTS: pipeline.py (for run_rag_pipeline), models.py (for types)
# =============================================================================

# =============================================================================
# THE STREAMLIT MENTAL MODEL — READ THIS FIRST
# =============================================================================
# Streamlit works differently from most web frameworks. There is no event loop,
# no callbacks, and no separate "update DOM" step. Instead:
#
#   EVERY TIME the user interacts with anything (types a character, clicks a
#   button, moves a slider), Streamlit RERUNS THIS ENTIRE FILE top-to-bottom.
#
# This means all your Python code runs again on every interaction.
#
# The implication: if you store results in a local variable like
#   result = run_rag_pipeline(query)
# ...that variable is gone the next time the script runs. This is why we use
# st.session_state — it's a dictionary that persists between reruns.
#
# Think of each rerun as a React re-render, but for the whole page.
# st.session_state is like React's useState hook — values survive re-renders.
# =============================================================================

import streamlit as st
# ↑ st is the conventional alias for streamlit. Every UI element is a function
#   call: st.title(), st.text_input(), st.button(), etc.

from pipeline import run_rag_pipeline
from models import MarketInsight, RetrievedChunk
from typing import List, Optional


# =============================================================================
# Page Configuration — must be the FIRST Streamlit call in the script
# =============================================================================

st.set_page_config(
    page_title="Market Intelligence System",
    page_icon="📈",
    layout="wide",      # "wide" uses the full browser width vs "centered" (default)
    initial_sidebar_state="expanded",  # Sidebar is visible on first load
)

# Custom CSS to improve card styling.
# st.markdown() with unsafe_allow_html=True lets you inject raw HTML/CSS.
# We use this sparingly — just for card borders and color accents.
st.markdown("""
    <style>
    .insight-card {
        background-color: #1e2130;
        border-radius: 10px;
        padding: 20px;
        border: 1px solid #2d3250;
        margin-bottom: 10px;
    }
    .direction-bullish { color: #00c853; font-weight: bold; }
    .direction-bearish { color: #ff1744; font-weight: bold; }
    .direction-mixed   { color: #ff9100; font-weight: bold; }
    .source-card {
        background-color: #1a1f35;
        border-left: 3px solid #4a6fa5;
        padding: 10px 14px;
        margin-bottom: 10px;
        border-radius: 0 6px 6px 0;
        font-size: 0.85em;
    }
    </style>
""", unsafe_allow_html=True)


# =============================================================================
# Session State Initialization
# =============================================================================
# st.session_state is a dict-like object. Keys you set here persist across
# all reruns of this script for the current user session (one browser tab).
#
# The pattern: check if a key exists; if not, create it with a default value.
# This "if key not in st.session_state" guard prevents resetting on every rerun.

if "insight" not in st.session_state:
    st.session_state.insight = None       # Will hold the MarketInsight object
    # ↑ None is Python's null value — means "no value yet"

if "chunks" not in st.session_state:
    st.session_state.chunks = []          # Will hold List[RetrievedChunk]

if "last_query" not in st.session_state:
    st.session_state.last_query = ""      # Tracks what was last analyzed

if "error" not in st.session_state:
    st.session_state.error = None         # Stores any error message to display


# =============================================================================
# Header
# =============================================================================

st.title("📈 Market Intelligence System")
st.caption(
    "RAG-powered AI that links macro events (Fed decisions, CPI, geopolitics) "
    "to asset price movements — ask anything about market history."
)
st.divider()  # Renders a horizontal rule


# =============================================================================
# Query Input Section
# =============================================================================

# st.columns([ratio1, ratio2]) creates side-by-side columns.
# [5, 1] means the first column is 5x as wide as the second.
col_input, col_button = st.columns([5, 1])

with col_input:
    # ↑ "with col_input:" is a context manager — any Streamlit calls inside
    #   this block render inside the first column.
    query = st.text_input(
        label="Ask a market intelligence question...",
        placeholder='e.g. "How did Bitcoin react to Fed rate hikes in 2023?"',
        label_visibility="collapsed",  # Hides the label text (placeholder handles it)
        key="query_input",             # Unique key for this widget in session_state
    )
    # ↑ key= gives this widget a stable identity across reruns. Streamlit uses
    #   it to decide whether the widget's value changed between reruns.

with col_button:
    # st.button() returns True only during the single rerun triggered by clicking it.
    # On all other reruns, it returns False. This is why we check "if analyze_clicked:"
    analyze_clicked = st.button(
        "Analyze",
        type="primary",    # Renders as a filled/colored button
        use_container_width=True,  # Stretch button to fill the column
    )


# =============================================================================
# Example Queries (quick-start suggestions)
# =============================================================================

st.caption("**Try these:**")
example_cols = st.columns(3)
# ↑ st.columns(3) creates 3 equal-width columns — no ratio specified means equal.

example_queries = [
    "How did Bitcoin react to the FTX collapse?",
    "What happened to stocks during Fed rate hikes in 2022?",
    "How did gold perform during the Ukraine war?",
]

# zip() pairs the columns with the queries: [(col, query), ...]
for col, example in zip(example_cols, example_queries):
    with col:
        # Each example is a small button. Clicking it populates the analysis.
        if st.button(example, use_container_width=True):
            # Directly run the pipeline for the example query.
            # We can't easily set the text_input value from a button click
            # (Streamlit doesn't support that directly), so we just run it.
            with st.spinner("Analyzing..."):
                try:
                    insight, chunks = run_rag_pipeline(example)
                    st.session_state.insight = insight
                    st.session_state.chunks = chunks
                    st.session_state.last_query = example
                    st.session_state.error = None
                except Exception as e:
                    st.session_state.error = str(e)


# =============================================================================
# Run Pipeline on Button Click
# =============================================================================

if analyze_clicked:
    if not query.strip():
        # st.warning() renders a yellow alert box
        st.warning("Please enter a question before clicking Analyze.")
    else:
        # st.spinner() shows a spinning indicator while the block executes.
        # The "with st.spinner(...):" syntax uses a context manager —
        # the spinner appears when the block starts and disappears when it ends.
        with st.spinner("Searching Pinecone and generating analysis..."):
            try:
                # Call the RAG pipeline — this is where the work happens.
                # run_rag_pipeline() returns a Tuple, and we unpack it directly:
                insight, chunks = run_rag_pipeline(query)
                # ↑ Tuple unpacking: if run_rag_pipeline returns (a, b),
                #   then insight = a and chunks = b in one assignment.

                # Store results in session_state so they survive the next rerun
                st.session_state.insight = insight
                st.session_state.chunks = chunks
                st.session_state.last_query = query
                st.session_state.error = None

            except Exception as e:
                # Catch any error from the pipeline (API errors, validation errors, etc.)
                # str(e) converts the exception object to its human-readable message.
                st.session_state.error = str(e)
                st.session_state.insight = None
                st.session_state.chunks = []


# =============================================================================
# Error Display
# =============================================================================

if st.session_state.error:
    st.error(f"Error: {st.session_state.error}")
    st.info("**Common fixes:**\n"
            "- Ensure `.env` is configured with valid API keys\n"
            "- Run `python ingest.py` first to populate the Pinecone index\n"
            "- Check your Pinecone index name matches `PINECONE_INDEX_NAME` in `.env`")


# =============================================================================
# Results Display — Main Panel
# =============================================================================

if st.session_state.insight is not None:
    # Retrieve from session_state
    insight: MarketInsight = st.session_state.insight
    # ↑ The ": MarketInsight" is a type annotation — just for editor tooling,
    #   Python doesn't enforce this. It helps your IDE give you autocomplete.

    st.subheader(f"Analysis: {st.session_state.last_query[:70]}")
    st.divider()

    # ---- Event Summary Card ----
    st.markdown("#### Event Summary")
    st.info(insight.event_summary)
    # ↑ st.info() renders a blue information box — good for neutral summaries.

    st.markdown("---")

    # ---- Key Metrics Row ----
    # Three metric widgets displayed side-by-side
    m1, m2, m3 = st.columns(3)
    # ↑ Multiple assignment: m1, m2, m3 = st.columns(3) unpacks the 3-element
    #   list returned by st.columns() into three separate variables.

    with m1:
        # st.metric() renders a large number with a label — good for KPIs
        confidence_pct = f"{insight.confidence_score:.0%}"
        # ↑ :.0% format spec: multiply by 100, round to 0 decimal places, add %
        #   0.85 → "85%",  0.5 → "50%"
        st.metric(
            label="Confidence Score",
            value=confidence_pct,
            delta=None,  # delta shows a green/red arrow — not needed here
        )

    with m2:
        direction_emoji = {"bullish": "🟢", "bearish": "🔴", "mixed": "🟡"}.get(
            insight.price_direction, "⚪"
        )
        # ↑ dict.get(key, default) returns the value for key, or default if key
        #   is missing. Here: "bullish" → "🟢", "bearish" → "🔴", else "⚪"
        st.metric(
            label="Overall Direction",
            value=f"{direction_emoji} {insight.price_direction.title()}",
            # ↑ .title() capitalizes the first letter: "bullish" → "Bullish"
        )

    with m3:
        st.metric(
            label="Assets Analyzed",
            value=str(len(insight.affected_assets)),
        )

    st.markdown("---")

    # ---- Affected Assets Table ----
    st.markdown("#### Affected Assets")

    if insight.affected_assets:
        # Create a column header row
        header_cols = st.columns([3, 2, 2])
        header_cols[0].markdown("**Asset**")
        header_cols[1].markdown("**Direction**")
        header_cols[2].markdown("**Magnitude**")
        st.markdown("---")

        for asset_move in insight.affected_assets:
            # Each row: asset name | colored direction badge | magnitude
            row_cols = st.columns([3, 2, 2])

            row_cols[0].markdown(f"**{asset_move.asset}**")

            # Color-code the direction
            dir_color = {
                "up": "🟢", "down": "🔴", "sideways": "🟡"
            }.get(asset_move.direction, "⚪")
            row_cols[1].markdown(f"{dir_color} {asset_move.direction.title()}")

            magnitude_text = asset_move.magnitude if asset_move.magnitude else "—"
            # ↑ "value if condition else fallback" is Python's ternary expression.
            #   Equivalent to: if asset_move.magnitude: ... else: "—"
            row_cols[2].markdown(magnitude_text)
    else:
        st.markdown("_No specific asset movements identified._")

    st.markdown("---")

    # ---- Reasoning Expander ----
    # st.expander() creates a collapsible section — good for secondary info
    with st.expander("View LLM Reasoning", expanded=False):
        st.markdown(insight.reasoning)


# =============================================================================
# Sidebar — Retrieved Sources
# =============================================================================
# The sidebar is the most impressive part of a RAG system for demos —
# it makes the retrieval step visible and shows WHERE the answer came from.

with st.sidebar:
    # ↑ "with st.sidebar:" is a context manager — all Streamlit calls inside
    #   this block render in the collapsible sidebar panel.

    st.header("Retrieved Sources")
    st.caption("Top chunks from Pinecone that informed this analysis")
    st.divider()

    chunks: List[RetrievedChunk] = st.session_state.chunks

    if not chunks:
        st.info("Run an analysis to see which source documents were retrieved.")
    else:
        for i, chunk in enumerate(chunks, start=1):
            # Score bar: visual representation of similarity score
            score_pct = int(chunk.score * 100)  # Convert 0.85 → 85

            st.markdown(f"**Source {i}** — `{chunk.source}`")

            # st.progress() renders a horizontal progress bar (0.0 to 1.0)
            st.progress(
                value=min(chunk.score, 1.0),  # Clamp to 1.0 max
                text=f"Similarity: {chunk.score:.1%}",
            )

            # Display a truncated preview of the chunk text
            preview_text = chunk.text[:300] + "..." if len(chunk.text) > 300 else chunk.text
            # ↑ Conditional expression: use full text if short, truncate if long.
            #   len(chunk.text) > 300 checks character count.

            st.markdown(
                f'<div class="source-card">{preview_text}</div>',
                unsafe_allow_html=True,
            )

            if i < len(chunks):  # Don't add a divider after the last chunk
                st.divider()

    # ---- Sidebar Footer ----
    st.divider()
    st.caption(
        "**How it works:** Your query is converted to a vector, "
        "Pinecone finds the most similar stored event vectors, "
        "and GPT-4o-mini synthesizes the top matches into a structured insight."
    )
