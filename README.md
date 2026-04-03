# Market Intelligence & Event Analysis System

A RAG-based AI system that links macro events (Fed rate hikes, CPI releases, geopolitical shocks) to asset price movements. Ask natural-language questions like *"How did Bitcoin react to Fed rate hikes in 2022?"* and get structured, source-grounded analysis.

---

## How It Works

```
sample_events.txt
      ↓  ingest.py  — chunk → embed (OpenAI) → store (Pinecone)
  Pinecone Vector Index
      ↓  retriever.py  — embed query → cosine similarity search → top-3 chunks
  Retrieved Chunks
      ↓  pipeline.py  — build prompt + context → GPT-4o-mini (JSON mode) → parse
  MarketInsight (Pydantic)
      ↓  app.py  — render card UI + sidebar sources
  Streamlit UI
```

---

## Setup

### 1. Clone and install dependencies

```bash
git clone <your-repo-url>
cd market-intelligence-system
python -m venv venv
source venv/bin/activate          # Mac/Linux
# venv\Scripts\activate           # Windows
pip install -r requirements.txt
```

### 2. Configure environment variables

```bash
cp .env.example .env
# Now edit .env with your real API keys
```

Required keys:
| Variable | Where to get it |
|---|---|
| `OPENAI_API_KEY` | [platform.openai.com/api-keys](https://platform.openai.com/api-keys) |
| `PINECONE_API_KEY` | [app.pinecone.io](https://app.pinecone.io) → API Keys |
| `PINECONE_INDEX_NAME` | Set to `market-events` (or any name you choose) |
| `PINECONE_ENVIRONMENT` | Your index's region, e.g. `us-east-1` |

### 3. Create Pinecone Index

Option A — let `ingest.py` create it automatically (recommended).

Option B — create manually in the Pinecone console:
- **Dimension:** 1536
- **Metric:** Cosine
- **Type:** Serverless

### 4. Ingest sample data

```bash
python ingest.py
```

Expected output:
```
[1/4] Loading text from: data/sample_events.txt
Loaded 12,847 characters from data/sample_events.txt
[2/4] Chunking text...
Split text into 34 chunks (chunk_size=500, overlap=50)
[3/4] Embedding chunks with OpenAI...
  Embedded batch 1: 34 chunks → 34 vectors
[4/4] Upserting to Pinecone...
  Upserted batch 1: 34 vectors
Done! Total vectors in Pinecone: 34
```

### 5. Run the app

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## Example Queries

- "How did Bitcoin react to the FTX collapse?"
- "What happened to stocks during Fed rate hikes in 2022?"
- "How did gold perform during the Ukraine war?"
- "What was the market reaction to the SVB bank collapse?"
- "How did NVIDIA stock respond to the AI boom in 2023?"
- "What assets benefited from rising inflation in 2022?"

---

## Project Structure

```
market-intelligence-system/
├── app.py           # Streamlit UI — reruns top-to-bottom on every user interaction
├── ingest.py        # One-time script: load → chunk → embed → upsert to Pinecone
├── retriever.py     # Embed query → Pinecone similarity search → top-k chunks
├── pipeline.py      # Chain retriever + LLM → structured MarketInsight
├── models.py        # Pydantic models: MarketInsight, RetrievedChunk, etc.
├── config.py        # Load API keys from .env, define constants
├── data/
│   └── sample_events.txt  # 12 real macro events with asset reactions
├── requirements.txt
├── .env.example
└── README.md
```

---

## Adding Your Own Events

Edit `data/sample_events.txt` — add new event sections in the same format, then re-run `python ingest.py`. The `upsert` operation is idempotent; existing vectors with the same IDs will be overwritten.

---

## GitHub Push Instructions

```bash
# Initialize git repository
git init

# Add all files (make sure .env is in .gitignore first!)
echo ".env" >> .gitignore
git add .

# First commit
git commit -m "Initial commit: Market Intelligence RAG system"

# Create GitHub repo and push (requires GitHub CLI: brew install gh)
gh repo create market-intelligence-system --public --push --source=.
```

Or via HTTPS (without GitHub CLI):
```bash
git remote add origin https://github.com/YOUR_USERNAME/market-intelligence-system.git
git branch -M main
git push -u origin main
```
