# AI-Powered Product Search Engine

Semantic product search for e-commerce using RAG (Retrieval-Augmented Generation).

A customer types a natural language query — *"lightweight shoes for summer running"* — and the system returns the best matching product with a reasoning explanation, as structured JSON.

---

## Architecture

```
Customer query
      │
      ▼
Sentence Transformers (all-MiniLM-L6-v2)
      │  embed query into 384-dimensional vector
      ▼
ChromaDB — semantic retrieval
      │  cosine similarity search → top 3 products
      ▼
LangChain chain (ChatPromptTemplate | ChatAnthropic | JsonOutputParser)
      │  LLM ranks retrieved products, picks best match
      ▼
Structured JSON result
      { product_name, category, price_inr, reason }
```

**Two-stage design:**
- **Retriever** (ChromaDB): finds semantically *similar* products — fast, no LLM cost
- **LLM** (Claude Haiku): picks the *best* match and explains *why* — applies reasoning

---

## Stack

| Layer | Technology |
|---|---|
| Embeddings | `sentence-transformers` — `all-MiniLM-L6-v2` |
| Vector DB | `chromadb` — persistent local store |
| LLM | Anthropic Claude Haiku via `langchain-anthropic` |
| Orchestration | LangChain LCEL (`prompt \| llm \| parser`) |
| Output | `JsonOutputParser` + Pydantic schema |

---

## Project Structure

```
ai-product-search/
├── products.json     # 20-product catalogue (name, category, description, price)
├── indexer.py        # embeds products → stores in ChromaDB
└── search.py         # interactive search engine
```

---

## Setup

```bash
# Install dependencies (uses existing venv)
pip install chromadb sentence-transformers langchain langchain-anthropic

# Set your Anthropic API key
export ANTHROPIC_API_KEY="your-key-here"

# Index the product catalogue
python3 indexer.py

# Run interactive search
python3 search.py
```

---

## Example

```
Search: something lightweight for summer running

Retrieved:
  [P001] AirStride Ultra Running Shoes — ₹3499
  [P002] CloudStep Walking Sneakers — ₹2199
  [P003] TrailBlaze Hiking Boots — ₹5999

Best match: AirStride Ultra Running Shoes (Footwear) — ₹3499
Why: Specifically designed for summer running with lightweight mesh
     construction (180g), breathable upper, and responsive foam sole.
```

---

## Why This Matters

Standard keyword search fails when customers use natural language:

| Query | Keyword search | This system |
|---|---|---|
| "lightweight summer shoes" | ❌ no exact match | ✅ finds running shoes by meaning |
| "track my fitness" | ❌ no keyword hit | ✅ retrieves smartwatch |
| "home gym equipment" | ❌ too broad | ✅ retrieves resistance bands |

---

## About

Built as part of a GenAI engineering learning project — applying RAG architecture to e-commerce product discovery. The same pattern powers search at scale for platforms like Flipkart, Nykaa, and JioMart.

**Author:** Priyanka Mishra — Senior SAP Commerce Lead transitioning to GenAI Engineering
