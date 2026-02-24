# DocMind - LLM-Powered Document Q&A System

> Upload any document, ask questions in natural language, get accurate answers with source citations — powered by RAG (Retrieval Augmented Generation).

🚀 **[Live Demo →](https://docmind-shreyaa.streamlit.app)**

---

## What It Does

DocMind lets you have a conversation with your documents. Upload PDFs, text files, markdown, or CSVs — then ask any question and get precise, grounded answers that cite exactly which document the information came from.

**Use cases:**
- Summarize a research paper in seconds
- Query a contract for specific clauses
- Extract insights from CSV data using natural language
- Cross-reference multiple documents in one conversation

---

## Demo

![DocMind Screenshot](screenshot.png)

---

## How It Works — RAG Pipeline

```
User uploads documents
        │
        ▼
┌─────────────────────────┐
│   Document Processor    │  ← Reads PDF, TXT, MD, CSV
│   Splits into ~400      │
│   character chunks      │
└──────────┬──────────────┘
           │
           ▼
┌─────────────────────────┐
│   OpenAI Embeddings     │  ← text-embedding-3-small
│   Converts each chunk   │
│   to a vector           │
└──────────┬──────────────┘
           │
           ▼
┌─────────────────────────┐
│   In-Memory Vector      │  ← Cosine similarity search
│   Store                 │
│   (no external DB)      │
└──────────┬──────────────┘
           │
     User asks question
           │
           ▼
┌─────────────────────────┐
│   Semantic Search       │  ← Finds top-4 relevant chunks
│   Retrieves most        │
│   relevant chunks       │
└──────────┬──────────────┘
           │
           ▼
┌─────────────────────────┐
│   GPT-4o / GPT-4o-mini  │  ← Grounded answer generation
│   Answers using only    │
│   retrieved context     │
│   + source citations    │
└─────────────────────────┘
```

---

## Features

- 📄 **Multi-format support** — PDF, TXT, Markdown, CSV
- 📚 **Multi-document** — upload and query multiple files at once
- 🔍 **Semantic search** — finds relevant content even without exact keyword matches
- 📌 **Source citations** — every answer shows which document it came from
- 🤖 **Model selection** — choose between GPT-4o, GPT-4o-mini, GPT-3.5-turbo
- 💬 **Conversation history** — ask follow-up questions in the same session
- ⚡ **Suggested questions** — auto-generated prompts to get started quickly
- 🌙 **Dark UI** — clean, professional interface

---

## Tech Stack

| Component | Technology |
|---|---|
| Frontend | Streamlit |
| LLM | OpenAI GPT-4o / GPT-4o-mini |
| Embeddings | OpenAI text-embedding-3-small |
| Vector Search | Cosine similarity (pure Python) |
| PDF Parsing | PyPDF2 |
| Language | Python 3.10+ |
| Deployment | Streamlit Cloud |

---

## Project Structure

```
docmind/
├── app.py           ← Complete app (single file — no extra dependencies)
├── requirements.txt ← Only 4 packages
├── .env.example     ← API key template
├── .gitignore
└── README.md
```

---

## Run Locally

### 1. Clone the repo
```bash
git clone https://github.com/shreyaa2308/docmind
cd docmind
```

### 2. Create virtual environment
```bash
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Mac
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Add your OpenAI API key
Create a `.env` file:
```
OPENAI_API_KEY=sk-your-key-here
```
Get your key at [platform.openai.com](https://platform.openai.com/api-keys)

### 5. Run
```bash
streamlit run app.py
```
Open `http://localhost:8501` in your browser.

---

## How to Use

1. **Add API key** — paste your OpenAI key in the sidebar
2. **Upload documents** — drag and drop PDF, TXT, MD, or CSV files
3. **Click "Process Documents"** — wait 10-20 seconds for indexing
4. **Ask questions** — type any question about your documents
5. **See cited answers** — each answer shows the source document

---

## Example Questions

Given a research paper:
- *"What methodology did the authors use?"*
- *"What were the main findings?"*
- *"What dataset was used in the experiments?"*
- *"What are the limitations of this study?"*

Given a legal document:
- *"What are the payment terms?"*
- *"What is the termination clause?"*
- *"Are there any non-compete clauses?"*

---

## Key Technical Decisions

**Why no LangChain?**
Built the RAG pipeline from scratch using only the OpenAI API — cleaner code, zero dependency conflicts, easier to understand and explain in interviews.

**Why cosine similarity over FAISS?**
For document Q&A at typical scale (under 10,000 chunks), pure Python cosine similarity is fast enough and removes the need for any vector database infrastructure.

**Why `temperature=0`?**
Ensures the model sticks strictly to retrieved document content and doesn't hallucinate or add information not present in the source.

**Why chunk overlap?**
40-character overlap between chunks ensures sentences at boundaries aren't split mid-thought, improving retrieval accuracy.

---

## Cost Estimate

Very low cost to run:
- Embedding 10 pages ≈ $0.0001
- Each question ≈ $0.001 (gpt-4o-mini)
- $5 OpenAI credit lasts months of testing

---

## References

- Lewis et al. (2020). *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*. NeurIPS 2020.
- OpenAI Embeddings Documentation: https://platform.openai.com/docs/guides/embeddings
