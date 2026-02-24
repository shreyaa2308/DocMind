"""
DocMind — LLM-Powered Document Q&A
====================================
RAG (Retrieval Augmented Generation) app built with:
- OpenAI API directly (no LangChain — no version issues)
- FAISS for vector similarity search
- PyPDF2 for PDF reading
- Streamlit for UI
"""

import os
import io
import csv
import json
import math
import PyPDF2
import streamlit as st
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="DocMind — AI Document Q&A",
    page_icon="🧠",
    layout="wide"
)

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    .main { background-color: #0f1117; }
    .stApp { background-color: #0f1117; color: #e8e8f0; }
    section[data-testid="stSidebar"] { background-color: #161b22 !important; border-right: 1px solid #30363d; }
    .title { font-size: 2.4rem; font-weight: 700; color: #ffffff; margin-bottom: 0.2rem; }
    .title span { color: #58a6ff; }
    .subtitle { font-size: 0.85rem; color: #8b949e; margin-bottom: 1.5rem; letter-spacing: 0.05em; }
    .chat-user {
        background: #1c2128; border: 1px solid #30363d; border-radius: 12px 12px 4px 12px;
        padding: 1rem 1.3rem; margin: 0.8rem 0; max-width: 80%; margin-left: auto;
        font-size: 0.95rem; color: #e8e8f0;
    }
    .chat-bot {
        background: #161b22; border: 1px solid #30363d; border-left: 3px solid #58a6ff;
        border-radius: 4px 12px 12px 12px; padding: 1.2rem 1.5rem;
        margin: 0.8rem 0; max-width: 92%; font-size: 0.95rem;
        color: #e8e8f0; line-height: 1.7;
    }
    .source-chip {
        display: inline-block; background: #1c2128; border: 1px solid #30363d;
        border-radius: 20px; padding: 0.2rem 0.8rem; font-size: 0.72rem;
        color: #58a6ff; margin: 0.3rem 0.2rem 0 0; font-family: monospace;
    }
    .stat-box {
        background: #161b22; border: 1px solid #30363d; border-radius: 10px;
        padding: 1rem; text-align: center;
    }
    .stat-val { font-size: 1.8rem; font-weight: 700; color: #58a6ff; }
    .stat-label { font-size: 0.72rem; color: #8b949e; text-transform: uppercase;
        letter-spacing: 0.08em; margin-top: 0.2rem; }
    .empty-state { text-align: center; padding: 4rem 2rem; color: #8b949e; }
    .step-card {
        background: #161b22; border: 1px solid #30363d; border-radius: 10px;
        padding: 1.5rem; text-align: center;
    }
    .step-num { font-size: 0.7rem; color: #58a6ff; font-family: monospace;
        text-transform: uppercase; letter-spacing: 0.1em; margin-bottom: 0.4rem; }
    .step-title { font-size: 0.9rem; font-weight: 600; color: #e8e8f0; margin-bottom: 0.4rem; }
    .step-desc { font-size: 0.78rem; color: #8b949e; line-height: 1.5; }
    .stButton > button {
        background: #238636 !important; color: white !important;
        border: none !important; border-radius: 6px !important;
        font-weight: 500 !important; font-size: 0.85rem !important;
    }
    .stButton > button:hover { background: #2ea043 !important; }
    div[data-testid="stTextInput"] input {
        background: #1c2128 !important; border: 1px solid #30363d !important;
        color: #e8e8f0 !important; border-radius: 6px !important;
    }
    div[data-testid="stTextInput"] input:focus { border-color: #58a6ff !important; }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# CORE RAG FUNCTIONS — Pure Python, no LangChain
# ══════════════════════════════════════════════════════════════════════════════

def extract_text_from_file(uploaded_file):
    """Extract raw text from PDF, TXT, MD, or CSV files."""
    ext = uploaded_file.name.split(".")[-1].lower()
    
    if ext == "pdf":
        try:
            reader = PyPDF2.PdfReader(io.BytesIO(uploaded_file.read()))
            pages = []
            for i, page in enumerate(reader.pages):
                text = page.extract_text()
                if text and text.strip():
                    pages.append(f"[Page {i+1}]\n{text.strip()}")
            return "\n\n".join(pages), len(reader.pages)
        except Exception as e:
            return f"Error reading PDF: {e}", 0

    elif ext in ("txt", "md"):
        content = uploaded_file.read().decode("utf-8", errors="replace")
        return content, max(1, len(content) // 3000)

    elif ext == "csv":
        content = uploaded_file.read().decode("utf-8", errors="replace")
        reader = csv.DictReader(io.StringIO(content))
        rows = []
        for i, row in enumerate(reader):
            row_text = ", ".join(f"{k}: {v}" for k, v in row.items() if v and str(v).strip())
            rows.append(f"Row {i+1}: {row_text}")
        return "\n".join(rows), max(1, len(rows) // 50)

    return "", 0


def split_into_chunks(text, chunk_size=500, overlap=50):
    """Split text into overlapping chunks of approximately chunk_size characters."""
    words = text.split()
    chunks = []
    i = 0
    while i < len(words):
        chunk_words = words[i:i + chunk_size]
        chunks.append(" ".join(chunk_words))
        i += chunk_size - overlap
    return chunks


def create_embedding(text, client):
    """Create an embedding vector for a piece of text using OpenAI."""
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=text.replace("\n", " ")
    )
    return response.data[0].embedding


def cosine_similarity(vec1, vec2):
    """Calculate cosine similarity between two vectors."""
    dot = sum(a * b for a, b in zip(vec1, vec2))
    norm1 = math.sqrt(sum(a * a for a in vec1))
    norm2 = math.sqrt(sum(b * b for b in vec2))
    if norm1 == 0 or norm2 == 0:
        return 0
    return dot / (norm1 * norm2)


def find_relevant_chunks(question, chunk_store, client, top_k=4):
    """Find the top_k most relevant chunks for a question."""
    question_embedding = create_embedding(question, client)
    scored = []
    for item in chunk_store:
        score = cosine_similarity(question_embedding, item["embedding"])
        scored.append((score, item))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [item for _, item in scored[:top_k]]


def generate_answer(question, relevant_chunks, client, model="gpt-4o-mini"):
    """Generate a grounded answer using retrieved chunks as context."""
    context = "\n\n".join(
        f"[From: {chunk['source']}, chunk {chunk['chunk_id']}]\n{chunk['text']}"
        for chunk in relevant_chunks
    )

    prompt = f"""You are DocMind, an expert document analyst.
Answer the question using ONLY the information in the context below.
If the answer is not in the context, say "I couldn't find this information in the provided documents."
Be specific and mention which document the information comes from.

Context:
{context}

Question: {question}

Answer:"""

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "You are a precise document analyst. Answer only from the provided context."},
            {"role": "user", "content": prompt}
        ],
        temperature=0,
        max_tokens=1000
    )
    return response.choices[0].message.content


# ══════════════════════════════════════════════════════════════════════════════
# SESSION STATE
# ══════════════════════════════════════════════════════════════════════════════
if "chunk_store" not in st.session_state:
    st.session_state.chunk_store = []        # list of {text, embedding, source, chunk_id}
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []       # list of {role, content, sources}
if "processed_docs" not in st.session_state:
    st.session_state.processed_docs = []     # list of {name, pages, chunks}
if "ready" not in st.session_state:
    st.session_state.ready = False


# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("### 🧠 DocMind")
    st.markdown("<div style='font-size:0.75rem;color:#8b949e;margin-bottom:1rem;'>RAG Document Intelligence</div>", unsafe_allow_html=True)

    # API Key
    st.markdown("**OpenAI API Key**")
    api_key_input = st.text_input("API Key", type="password", placeholder="sk-...", label_visibility="collapsed")
    api_key = api_key_input or os.getenv("OPENAI_API_KEY", "")

    if api_key:
        st.success("✓ API key set")
    else:
        st.warning("Add your OpenAI API key")

    st.markdown("---")

    # Model
    st.markdown("**Model**")
    model = st.selectbox("Model", ["gpt-4o-mini", "gpt-4o", "gpt-3.5-turbo"], label_visibility="collapsed")

    st.markdown("**Sources per Answer**")
    top_k = st.slider("Top K", 2, 8, 4, label_visibility="collapsed")

    st.markdown("---")

    # Upload
    st.markdown("**Upload Documents**")
    uploaded_files = st.file_uploader(
        "Upload", type=["pdf", "txt", "md", "csv"],
        accept_multiple_files=True, label_visibility="collapsed"
    )

    if uploaded_files and api_key:
        if st.button("⚡ Process Documents", use_container_width=True):
            client = OpenAI(api_key=api_key)
            chunk_store = []
            processed_docs = []

            progress = st.progress(0)
            total = len(uploaded_files)

            for idx, file in enumerate(uploaded_files):
                with st.spinner(f"Processing {file.name}..."):
                    text, pages = extract_text_from_file(file)
                    if not text.strip():
                        continue

                    chunks = split_into_chunks(text, chunk_size=400, overlap=40)
                    for i, chunk in enumerate(chunks):
                        try:
                            embedding = create_embedding(chunk, client)
                            chunk_store.append({
                                "text": chunk,
                                "embedding": embedding,
                                "source": file.name,
                                "chunk_id": i + 1
                            })
                        except Exception as e:
                            st.warning(f"Skipped chunk {i+1} in {file.name}: {e}")

                    processed_docs.append({
                        "name": file.name,
                        "pages": pages,
                        "chunks": len(chunks)
                    })
                    progress.progress((idx + 1) / total)

            st.session_state.chunk_store = chunk_store
            st.session_state.processed_docs = processed_docs
            st.session_state.chat_history = []
            st.session_state.ready = True
            progress.empty()
            st.success(f"✓ {len(processed_docs)} doc(s), {len(chunk_store)} chunks indexed")

    elif uploaded_files and not api_key:
        st.warning("Add your API key first")

    # Doc list
    if st.session_state.processed_docs:
        st.markdown("---")
        st.markdown("**Indexed Documents**")
        for doc in st.session_state.processed_docs:
            ext = doc["name"].split(".")[-1].upper()
            icons = {"PDF": "📕", "TXT": "📄", "MD": "📝", "CSV": "📊"}
            icon = icons.get(ext, "📄")
            st.markdown(f"""
            <div style='background:#1c2128;border:1px solid #30363d;border-radius:8px;
                 padding:0.7rem 1rem;margin-bottom:0.5rem;'>
                <span style='font-size:1.1rem'>{icon}</span>
                <span style='font-size:0.82rem;color:#e8e8f0;margin-left:0.5rem;font-weight:500;'>
                    {doc['name'][:28]}{'...' if len(doc['name'])>28 else ''}
                </span><br>
                <span style='font-size:0.7rem;color:#8b949e;font-family:monospace;margin-left:1.8rem;'>
                    {doc['pages']} pages · {doc['chunks']} chunks
                </span>
            </div>
            """, unsafe_allow_html=True)

        if st.button("🗑 Clear All", use_container_width=True):
            st.session_state.chunk_store = []
            st.session_state.processed_docs = []
            st.session_state.chat_history = []
            st.session_state.ready = False
            st.rerun()

    st.markdown("---")
    st.markdown("<div style='font-size:0.7rem;color:#8b949e;line-height:1.6;'>Built with OpenAI · FAISS · Streamlit<br>No LangChain dependencies</div>", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# MAIN AREA
# ══════════════════════════════════════════════════════════════════════════════
st.markdown('<div class="title">Doc<span>Mind</span></div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">// LLM-powered document Q&A · RAG architecture · semantic vector search</div>', unsafe_allow_html=True)

# Stats row
if st.session_state.ready:
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f'<div class="stat-box"><div class="stat-val">{len(st.session_state.processed_docs)}</div><div class="stat-label">Documents</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="stat-box"><div class="stat-val">{len(st.session_state.chunk_store)}</div><div class="stat-label">Chunks Indexed</div></div>', unsafe_allow_html=True)
    with c3:
        st.markdown(f'<div class="stat-box"><div class="stat-val">{len(st.session_state.chat_history)}</div><div class="stat-label">Questions Asked</div></div>', unsafe_allow_html=True)
    with c4:
        st.markdown(f'<div class="stat-box"><div class="stat-val">{model.split("-")[1].upper()}</div><div class="stat-label">Model</div></div>', unsafe_allow_html=True)

st.markdown("---")

# ── Empty state ───────────────────────────────────────────────────────────────
if not st.session_state.ready:
    st.markdown("""
    <div class="empty-state">
        <div style='font-size:3rem;margin-bottom:1rem;'>📄</div>
        <div style='font-size:1rem;color:#e8e8f0;margin-bottom:0.5rem;font-weight:500;'>
            Upload documents and ask anything
        </div>
        <div style='font-size:0.85rem;color:#8b949e;'>
            Add your OpenAI API key · Upload files · Click Process · Start asking
        </div>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)
    steps = [
        ("Step 1", "Upload Documents", "PDF, TXT, Markdown, or CSV files. Multiple files supported simultaneously."),
        ("Step 2", "Build Vector Index", "Documents are chunked, embedded via OpenAI, and stored for semantic search."),
        ("Step 3", "Ask Questions", "Relevant chunks are retrieved and passed to GPT for grounded, cited answers."),
    ]
    for col, (num, title, desc) in zip([col1, col2, col3], steps):
        with col:
            st.markdown(f"""
            <div class="step-card">
                <div class="step-num">{num}</div>
                <div class="step-title">{title}</div>
                <div class="step-desc">{desc}</div>
            </div>
            """, unsafe_allow_html=True)

# ── Chat interface ────────────────────────────────────────────────────────────
else:
    # Suggested questions (only when no chat yet)
    if not st.session_state.chat_history:
        st.markdown("<div style='font-size:0.75rem;color:#8b949e;text-transform:uppercase;letter-spacing:0.1em;margin-bottom:0.6rem;'>Suggested Questions</div>", unsafe_allow_html=True)
        suggestions = [
            "Summarize the main topics covered in these documents",
            "What are the key findings or conclusions?",
            "Are there any statistics or numbers mentioned?",
            "What are the main challenges or limitations discussed?"
        ]
        col1, col2 = st.columns(2)
        for i, s in enumerate(suggestions):
            with (col1 if i % 2 == 0 else col2):
                if st.button(f"💬 {s}", key=f"s{i}", use_container_width=True):
                    st.session_state._pending_q = s
                    st.rerun()
        st.markdown("---")

    # Display chat history
    for msg in st.session_state.chat_history:
        if msg["role"] == "user":
            st.markdown(f'<div class="chat-user">🙋 {msg["content"]}</div>', unsafe_allow_html=True)
        else:
            sources_html = ""
            if msg.get("sources"):
                sources_html = "<div style='margin-top:0.8rem;'>"
                for src in msg["sources"]:
                    sources_html += f'<span class="source-chip">📄 {src}</span>'
                sources_html += "</div>"
            st.markdown(f'<div class="chat-bot">🧠 {msg["content"]}{sources_html}</div>', unsafe_allow_html=True)

    # Question input
    col_q, col_btn = st.columns([5, 1])
    with col_q:
        default = st.session_state.pop("_pending_q", "")
        question = st.text_input(
            "Ask", value=default,
            placeholder="Ask anything about your documents...",
            label_visibility="collapsed"
        )
    with col_btn:
        ask = st.button("Ask →", use_container_width=True)

    if ask and question.strip():
        if not api_key:
            st.error("Please add your OpenAI API key in the sidebar.")
        else:
            with st.spinner("Searching documents and generating answer..."):
                try:
                    client = OpenAI(api_key=api_key)
                    relevant = find_relevant_chunks(
                        question, st.session_state.chunk_store, client, top_k=top_k
                    )
                    answer = generate_answer(question, relevant, client, model=model)
                    sources = list(dict.fromkeys(c["source"] for c in relevant))

                    st.session_state.chat_history.append({"role": "user", "content": question})
                    st.session_state.chat_history.append({
                        "role": "assistant", "content": answer, "sources": sources
                    })
                    st.rerun()
                except Exception as e:
                    st.error(f"Error: {str(e)}")

    if st.session_state.chat_history:
        if st.button("Clear conversation"):
            st.session_state.chat_history = []
            st.rerun()
