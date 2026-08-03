import hashlib
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Dict, List

import groq
import numpy as np
import streamlit as st
import chromadb
from dotenv import load_dotenv
from langchain_community.document_loaders import PyMuPDFLoader, TextLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

load_dotenv()

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
TEXT_DIR = DATA_DIR / "text_files"
PDF_DIR = DATA_DIR / "PDFs"
VECTOR_STORE_DIR = DATA_DIR / "vector_store"
COLLECTION_NAME = "rag_documents"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
GROQ_MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150

st.set_page_config(
    page_title="Lumina RAG Studio",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [data-testid="stAppViewContainer"] {
        font-family: 'Inter', sans-serif;
        background: radial-gradient(circle at top, #0f172a 0%, #020817 35%, #020617 100%);
        color: #e2e8f0;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    .top-hero {
        background: linear-gradient(135deg, rgba(15,23,42,0.96), rgba(30,41,59,0.9));
        border: 1px solid rgba(148,163,184,0.2);
        border-radius: 24px;
        padding: 2rem 1.6rem;
        box-shadow: 0 20px 45px rgba(15, 23, 42, 0.4);
        margin-bottom: 1.5rem;
    }

    .title-gradient {
        background: linear-gradient(90deg, #a78bfa, #67e8f9, #34d399);
        -webkit-background-clip: text;
        background-clip: text;
        color: transparent;
        font-weight: 800;
    }

    .metric-card {
        background: rgba(15, 23, 42, 0.8);
        border: 1px solid rgba(148, 163, 184, 0.2);
        border-radius: 20px;
        padding: 1rem 1.15rem;
        box-shadow: 0 12px 25px rgba(15, 23, 42, 0.25);
        height: 100%;
    }

    .info-pill {
        display: inline-block;
        background: rgba(94, 234, 212, 0.12);
        color: #a7f3d0;
        border: 1px solid rgba(94, 234, 212, 0.25);
        border-radius: 999px;
        padding: 0.45rem 0.8rem;
        font-size: 0.76rem;
        font-weight: 600;
        letter-spacing: 0.03em;
        margin-bottom: 0.8rem;
    }

    [data-testid="stSidebar"] {
        background: rgba(2, 6, 23, 0.88);
        border-right: 1px solid rgba(148, 163, 184, 0.12);
    }

    .stButton > button {
        background: linear-gradient(135deg, #8b5cf6, #06b6d4);
        color: white;
        border: none;
        border-radius: 12px;
        font-weight: 700;
        padding: 0.7rem 1rem;
        box-shadow: 0 10px 25px rgba(59, 130, 246, 0.3);
    }

    .stButton > button:hover {
        filter: brightness(1.08);
    }

    .source-card {
        background: rgba(15, 23, 42, 0.78);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 16px;
        padding: 0.9rem 1rem;
        margin-top: 0.7rem;
    }

    .answer-box {
        background: rgba(15, 118, 110, 0.14);
        border: 1px solid rgba(45, 212, 191, 0.24);
        border-radius: 18px;
        padding: 1.2rem;
        line-height: 1.55;
    }

    /* Pipeline diagram */
    .pipeline-row {
        display: flex;
        align-items: stretch;
        gap: 0.4rem;
        overflow-x: auto;
        padding-bottom: 0.5rem;
        margin-bottom: 0.4rem;
    }

    .pipeline-step {
        flex: 1 1 0;
        min-width: 148px;
        background: rgba(15, 23, 42, 0.75);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 16px;
        padding: 0.85rem 0.8rem;
        text-align: center;
        transition: border-color 0.2s ease, box-shadow 0.2s ease;
    }

    .pipeline-step.active {
        border-color: rgba(103, 232, 249, 0.55);
        box-shadow: 0 0 0 1px rgba(103, 232, 249, 0.25), 0 10px 25px rgba(8, 145, 178, 0.18);
    }

    .pipeline-icon {
        font-size: 1.4rem;
        margin-bottom: 0.35rem;
    }

    .pipeline-title {
        font-size: 0.78rem;
        font-weight: 700;
        color: #e2e8f0;
    }

    .pipeline-sub {
        font-size: 0.68rem;
        color: #94a3b8;
        margin-top: 0.15rem;
    }

    .pipeline-arrow {
        display: flex;
        align-items: center;
        justify-content: center;
        color: #475569;
        font-size: 1.1rem;
        flex: 0 0 auto;
        padding: 0 0.1rem;
    }

    /* Similarity bar chart */
    .sim-row {
        display: flex;
        align-items: center;
        gap: 0.7rem;
        margin: 0.55rem 0;
    }

    .sim-label {
        flex: 0 0 190px;
        font-size: 0.76rem;
        color: #cbd5e1;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }

    .sim-track {
        flex: 1 1 auto;
        background: rgba(148, 163, 184, 0.12);
        border-radius: 999px;
        height: 14px;
        position: relative;
        overflow: hidden;
    }

    .sim-fill {
        height: 100%;
        border-radius: 999px;
        background: linear-gradient(90deg, #0891b2, #22d3ee);
    }

    .sim-value {
        flex: 0 0 58px;
        font-size: 0.76rem;
        font-weight: 700;
        color: #67e8f9;
        text-align: right;
        font-variant-numeric: tabular-nums;
    }

    .chunk-chip {
        display: inline-block;
        background: rgba(139, 92, 246, 0.14);
        color: #c4b5fd;
        border: 1px solid rgba(139, 92, 246, 0.28);
        border-radius: 8px;
        padding: 0.15rem 0.5rem;
        font-size: 0.68rem;
        font-weight: 700;
        margin-right: 0.4rem;
    }

    .stage-label {
        font-size: 0.72rem;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        color: #67e8f9;
        font-weight: 700;
        margin: 1rem 0 0.35rem 0;
    }
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Pipeline diagram
# ---------------------------------------------------------------------------

INDEXING_STAGES = [
    ("📄", "Upload / Load", "PDF & text files"),
    ("✂️", "Chunking", f"{CHUNK_SIZE} chars, {CHUNK_OVERLAP} overlap"),
    ("🧠", "Embedding", EMBEDDING_MODEL_NAME),
    ("🗄️", "Vector Store", "ChromaDB (cosine)"),
]

QUERY_STAGES = [
    ("❓", "Your Question", "natural language"),
    ("🧠", "Query Embedding", EMBEDDING_MODEL_NAME),
    ("📐", "Cosine Similarity", "ChromaDB ANN search"),
    ("🎯", "Top-K Chunks", "most relevant passages"),
    ("💬", "LLM Answer", f"Groq · {GROQ_MODEL}"),
]


def render_stage_row(stages: List[tuple], active_index: int = -1) -> None:
    parts = ["<div class='pipeline-row'>"]
    for idx, (icon, title, sub) in enumerate(stages):
        active_class = " active" if idx == active_index else ""
        parts.append(
            f"""
            <div class="pipeline-step{active_class}">
                <div class="pipeline-icon">{icon}</div>
                <div class="pipeline-title">{title}</div>
                <div class="pipeline-sub">{sub}</div>
            </div>
            """
        )
        if idx < len(stages) - 1:
            parts.append("<div class='pipeline-arrow'>&#8594;</div>")
    parts.append("</div>")
    st.markdown("".join(parts), unsafe_allow_html=True)


def render_similarity_bars(hits: List[Dict[str, Any]]) -> None:
    rows = ["<div>"]
    for idx, hit in enumerate(hits, start=1):
        pct = max(0.0, min(1.0, hit.get("similarity", 0.0))) * 100
        label = f"#{idx} · {hit['source']}"
        rows.append(
            f"""
            <div class="sim-row">
                <div class="sim-label" title="{label}">{label}</div>
                <div class="sim-track"><div class="sim-fill" style="width:{pct:.1f}%;"></div></div>
                <div class="sim-value">{pct:.1f}%</div>
            </div>
            """
        )
    rows.append("</div>")
    st.markdown("".join(rows), unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Core RAG functions
# ---------------------------------------------------------------------------

@st.cache_resource
def get_embedding_model() -> SentenceTransformer:
    return SentenceTransformer(EMBEDDING_MODEL_NAME)


@st.cache_resource
def get_llm_client() -> groq.Groq:
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY is not set. Add it to a .env file or your environment."
        )
    return groq.Groq(api_key=api_key)


@st.cache_resource
def get_vector_collection():
    VECTOR_STORE_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(VECTOR_STORE_DIR))
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine", "description": "Local RAG knowledge base"},
    )


def clean_text(value: str) -> str:
    return re.sub(r"\s+", " ", value or "").strip()


def load_local_documents() -> List[Document]:
    docs: List[Document] = []
    search_paths = [TEXT_DIR, PDF_DIR]

    for root in search_paths:
        if not root.exists():
            continue

        for file_path in sorted(root.rglob("*")):
            if file_path.is_dir():
                continue

            suffix = file_path.suffix.lower()
            try:
                if suffix in {".txt", ".md", ".csv"}:
                    loader = TextLoader(str(file_path), encoding="utf-8", autodetect_encoding=True)
                    loaded = loader.load()
                    for doc in loaded:
                        doc.metadata["source"] = str(file_path.name)
                        docs.append(doc)
                elif suffix == ".pdf":
                    loader = PyMuPDFLoader(str(file_path))
                    loaded = loader.load()
                    for doc in loaded:
                        doc.metadata["source"] = str(file_path.name)
                        docs.append(doc)
            except Exception as exc:
                st.warning(f"Skipped {file_path.name}: {exc}")

    return docs


def load_uploaded_documents(uploaded_files) -> List[Document]:
    documents: List[Document] = []

    for uploaded in uploaded_files:
        file_name = uploaded.name
        suffix = Path(file_name).suffix.lower()
        content = uploaded.read()

        if suffix in {".txt", ".md"}:
            text = content.decode("utf-8", errors="ignore")
            documents.append(Document(page_content=text, metadata={"source": file_name}))
        elif suffix == ".pdf":
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
                temp_file.write(content)
                temp_path = temp_file.name
            try:
                loader = PyMuPDFLoader(temp_path)
                loaded = loader.load()
                for doc in loaded:
                    doc.metadata["source"] = file_name
                    documents.append(doc)
            finally:
                try:
                    os.unlink(temp_path)
                except OSError:
                    pass

    return documents


def split_documents(documents: List[Document]) -> List[Document]:
    if not documents:
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    return chunks


def add_documents_to_store(documents: List[Document], status) -> Dict[str, Any]:
    result = {"chunks": 0, "embed_dim": 0, "total_vectors": 0}
    if not documents:
        return result

    total_chars = sum(len(doc.page_content) for doc in documents)
    status.write(
        f"**Step 1 · Loading** — read {len(documents)} document page(s), "
        f"{total_chars:,} characters total."
    )

    collection = get_vector_collection()
    chunks = split_documents(documents)
    result["chunks"] = len(chunks)

    if not chunks:
        return result

    status.write(
        f"**Step 2 · Chunking** — `RecursiveCharacterTextSplitter` "
        f"(chunk size **{CHUNK_SIZE}**, overlap **{CHUNK_OVERLAP}**) produced "
        f"**{len(chunks)}** chunks."
    )
    preview_rows = [
        {
            "#": idx + 1,
            "source": chunk.metadata.get("source", "unknown"),
            "characters": len(chunk.page_content),
            "preview": chunk.page_content[:120].replace("\n", " ") + "…",
        }
        for idx, chunk in enumerate(chunks[:6])
    ]
    status.dataframe(preview_rows, width="stretch", hide_index=True)

    texts = [clean_text(chunk.page_content) for chunk in chunks]
    model = get_embedding_model()
    embeddings = model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
    result["embed_dim"] = embeddings.shape[1] if embeddings.ndim == 2 else len(embeddings[0])

    status.write(
        f"**Step 3 · Embedding** — encoded with `{EMBEDDING_MODEL_NAME}` into "
        f"**{result['embed_dim']}-dimensional** normalized vectors."
    )
    status.code(
        "vector[0][:8] = " + np.array2string(embeddings[0][:8], precision=4, separator=", "),
        language="text",
    )

    ids = [
        hashlib.sha256(
            f"{chunk.metadata.get('source', 'unknown')}::{chunk.page_content}".encode("utf-8")
        ).hexdigest()
        for chunk in chunks
    ]
    metadatas = [{
        "source": chunk.metadata.get("source", "unknown"),
        "page": chunk.metadata.get("page", 0),
        "content_length": len(chunk.page_content),
    } for chunk in chunks]

    collection.upsert(
        ids=ids,
        documents=texts,
        metadatas=metadatas,
        embeddings=embeddings.tolist(),
    )
    result["total_vectors"] = collection.count()

    status.write(
        f"**Step 4 · Storing** — upserted into ChromaDB collection "
        f"`{COLLECTION_NAME}` (metric: cosine, stable content-hash IDs so "
        f"re-indexing never creates duplicates). Collection now holds "
        f"**{result['total_vectors']}** vectors, persisted at `data/vector_store/`."
    )

    return result


def clear_vector_store() -> None:
    client = chromadb.PersistentClient(path=str(VECTOR_STORE_DIR))
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    get_vector_collection.clear()


def cosine_similarity(vector_a: List[float], vector_b: List[float]) -> float:
    a = np.asarray(vector_a, dtype=np.float32)
    b = np.asarray(vector_b, dtype=np.float32)
    norm_product = np.linalg.norm(a) * np.linalg.norm(b)
    if norm_product == 0:
        return 0.0
    return float(np.dot(a, b) / norm_product)


def query_documents(
    question: str,
    top_k: int,
    status,
    source_filter: List[str] | None = None,
) -> List[Dict[str, Any]]:
    question = clean_text(question)
    if not question:
        return []

    model = get_embedding_model()
    collection = get_vector_collection()
    query_vector = model.encode([question], normalize_embeddings=True, convert_to_numpy=True)[0]

    status.write(
        f"**Step 1 · Embed the question** — encoded into a "
        f"**{query_vector.shape[0]}-dimensional** vector with `{EMBEDDING_MODEL_NAME}`."
    )
    status.code(
        "query_vector[:8] = " + np.array2string(query_vector[:8], precision=4, separator=", "),
        language="text",
    )

    scope_note = f" scoped to {len(source_filter)} selected source(s)" if source_filter else ""
    status.write(
        f"**Step 2 · Search ChromaDB** — running an approximate nearest-neighbor "
        f"search (HNSW index, cosine metric) for the top **{top_k}** matches{scope_note}."
    )

    where_clause = {"source": {"$in": source_filter}} if source_filter else None
    result = collection.query(
        query_embeddings=[query_vector.tolist()],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
        where=where_clause,
    )

    hits: List[Dict[str, Any]] = []
    docs = result.get("documents", [[]])[0]
    metas = result.get("metadatas", [[]])[0]
    distances = result.get("distances", [[]])[0]

    if not docs:
        return hits

    doc_vectors = model.encode(docs, normalize_embeddings=True, convert_to_numpy=True)
    if doc_vectors.ndim == 1:
        doc_vectors = np.expand_dims(doc_vectors, axis=0)

    for idx, doc in enumerate(docs):
        distance = float(distances[idx]) if idx < len(distances) else 0.0
        similarity = cosine_similarity(query_vector.tolist(), doc_vectors[idx].tolist())
        if similarity <= 0 and distance > 0:
            similarity = max(0.0, 1.0 - distance)

        hits.append({
            "content": doc,
            "source": metas[idx].get("source", "unknown") if idx < len(metas) else "unknown",
            "page": metas[idx].get("page", 0) if idx < len(metas) else 0,
            "distance": distance,
            "similarity": round(max(0.0, similarity), 4),
        })

    hits.sort(key=lambda item: item["similarity"], reverse=True)

    status.write(f"**Step 3 · Rank by cosine similarity** — {len(hits)} candidate chunk(s) scored:")
    render_similarity_bars(hits)

    return hits


RAG_SYSTEM_PROMPT = (
    "You are a precise research assistant answering questions about a user's "
    "document collection. Answer strictly using the provided context passages. "
    "If the context does not contain the answer, say so plainly instead of "
    "guessing. Cite sources inline using the bracketed labels given with each "
    "passage, e.g. [Source 1]."
)


def build_prompt(question: str, hits: List[Dict[str, Any]]) -> str:
    context_blocks = []
    for idx, hit in enumerate(hits, start=1):
        context_blocks.append(
            f"[Source {idx} — {hit['source']} — similarity {hit['similarity']:.2%}]\n{hit['content']}"
        )
    context = "\n\n".join(context_blocks)

    return (
        f"Context passages:\n\n{context}\n\n"
        f"Question: {question}\n\n"
        "Answer the question using only the context above."
    )


def build_answer(question: str, hits: List[Dict[str, Any]], status) -> str:
    if not hits:
        return "I couldn't find relevant information in the indexed documents yet. Try uploading different content or indexing more files."

    user_prompt = build_prompt(question, hits)

    status.write(
        f"**Step 4 · Build the grounded prompt** — top **{len(hits)}** chunks are "
        f"packed into the LLM context window with citation labels."
    )
    with status.expander("View the exact prompt sent to the LLM", expanded=False):
        st.code(user_prompt, language="text")

    status.write(f"**Step 5 · Generate the answer** — calling Groq (`{GROQ_MODEL}`)...")

    try:
        client = get_llm_client()
        response = client.chat.completions.create(
            model=GROQ_MODEL,
            max_tokens=1024,
            messages=[
                {"role": "system", "content": RAG_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        )
        return response.choices[0].message.content.strip()
    except RuntimeError as exc:
        return f"⚠️ {exc}"
    except groq.APIError as exc:
        return f"⚠️ The language model request failed: {exc}"


def render_metrics(doc_count: int, chunk_count: int, source_count: int, embed_dim: int) -> None:
    cols = st.columns(4)
    info = [
        ("Vectors stored", doc_count),
        ("Sources", source_count),
        ("Embedding dims", embed_dim if embed_dim else "—"),
        ("Vector DB", "ChromaDB"),
    ]
    for col, (label, value) in zip(cols, info):
        with col:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div style="font-size: 0.8rem; opacity: 0.7;">{label}</div>
                    <div style="font-size: 2rem; font-weight: 800; margin-top: 0.25rem;">{value}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def main() -> None:
    st.markdown(
        """
        <div class="top-hero">
            <div class="info-pill">LOCAL ENTERPRISE RAG</div>
            <h1 class="title-gradient">Lumina RAG Studio</h1>
            <p style="font-size: 1.06rem; color: #cbd5e1; margin: 0; max-width: 780px;">
                Upload files, watch them get chunked and embedded into a persistent vector store,
                then ask questions and see exactly how the answer is retrieved and generated.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("<div class='stage-label'>Indexing pipeline</div>", unsafe_allow_html=True)
    render_stage_row(INDEXING_STAGES)
    st.markdown("<div class='stage-label'>Retrieval &amp; answer pipeline</div>", unsafe_allow_html=True)
    render_stage_row(QUERY_STAGES)

    with st.sidebar:
        st.header("Knowledge Base")
        st.caption("Add content to your RAG workspace")
        uploaded_files = st.file_uploader(
            "Upload PDFs or text files",
            type=["pdf", "txt", "md"],
            accept_multiple_files=True,
        )

        local_docs = load_local_documents()
        local_sources = sorted({doc.metadata.get("source", "unknown") for doc in local_docs})
        st.info(f"Found {len(local_sources)} local source files in the project data folders.")

        if st.button("Build / Refresh Index", width="stretch"):
            if uploaded_files:
                uploaded_docs = load_uploaded_documents(uploaded_files)
                total_docs = local_docs + uploaded_docs
            else:
                total_docs = local_docs

            if not total_docs:
                st.warning("No documents available to index yet.")
            else:
                with st.status("Running the indexing pipeline...", expanded=True) as status:
                    stats = add_documents_to_store(total_docs, status)
                    status.update(
                        label=f"Indexing complete — {stats['chunks']} chunks stored",
                        state="complete",
                    )
                st.success(f"Index refreshed successfully. {stats['chunks']} chunks stored.")
                st.rerun()

        st.divider()
        st.caption("Old or unrelated documents mixing into answers? Wipe the store and rebuild.")
        confirm_clear = st.checkbox("Confirm: I want to delete all indexed vectors")
        if st.button("Clear Vector Store", width="stretch", disabled=not confirm_clear):
            clear_vector_store()
            st.success("Vector store cleared. Click 'Build / Refresh Index' to re-index.")
            st.rerun()

    collection = get_vector_collection()
    stored_count = collection.count()
    embed_dim = get_embedding_model().get_sentence_embedding_dimension()
    all_sources = sorted({
        meta.get("source", "unknown")
        for meta in collection.get(include=["metadatas"]).get("metadatas", [])
    }) if stored_count else []

    if stored_count == 0:
        render_metrics(0, 0, 0, embed_dim)
        st.markdown("### Start by building your knowledge base")
        st.markdown(
            "Upload files in the sidebar or rely on the project sample documents to create a searchable vector index."
        )
    else:
        render_metrics(stored_count, stored_count, len(all_sources), embed_dim)

    tabs = st.tabs(["Ask Questions", "Source Library"])

    with tabs[0]:
        col_q, col_k = st.columns([4, 1])
        with col_q:
            question = st.text_area(
                "Ask a question about your documents",
                height=140,
                placeholder="Example: What are the main ideas in the uploaded content?",
            )
        with col_k:
            top_k = st.slider("Top-K chunks", min_value=1, max_value=10, value=4)

        selected_sources = st.multiselect(
            "Limit search to specific document(s) — leave empty to search everything indexed",
            options=all_sources,
            default=[],
            help="Use this to make sure your answer only comes from the file you care about, "
            "especially if the store has multiple documents indexed.",
        )
        source_filter = selected_sources if selected_sources else None

        if st.button("Search knowledge base", width="stretch"):
            if not question.strip():
                st.warning("Please enter a question first.")
            else:
                with st.status("Running the retrieval pipeline...", expanded=True) as status:
                    hits = query_documents(question, top_k=top_k, status=status, source_filter=source_filter)

                    if not hits:
                        st.warning("No relevant matches were found. Try re-indexing or using a different question.")
                        status.update(label="Retrieval finished: no matches found", state="error")
                    else:
                        answer = build_answer(question, hits, status)
                        status.update(label="Retrieval complete", state="complete")

                if hits:
                    st.markdown("### Answer")
                    st.markdown(f"<div class='answer-box'>{answer}</div>", unsafe_allow_html=True)

                    st.markdown("### Relevant passages")
                    for idx, hit in enumerate(hits, start=1):
                        score_pct = hit.get("similarity", 0.0) * 100
                        st.markdown(
                            f"""
                            <div class="source-card">
                                <span class="chunk-chip">CHUNK {idx}</span>
                                <span style="font-size: 0.75rem; color: #7dd3fc; font-weight: 700;">{hit['source']} • Cosine similarity: {score_pct:.2f}%</span>
                                <div style="color: #e2e8f0; margin-top: 0.5rem;">{hit['content'][:550]}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

    with tabs[1]:
        st.markdown("### Project documents")
        local_files = local_docs
        if not local_files:
            st.info("No files discovered yet. Add documents to the data folder or upload some files.")
        else:
            for doc in local_files[:10]:
                source = doc.metadata.get("source", "unknown")
                preview = doc.page_content[:220].replace("\n", " ")
                st.markdown(
                    f"""
                    <div class="source-card">
                        <div style="font-size: 0.74rem; color: #a78bfa; font-weight: 700;">{source}</div>
                        <div style="margin-top: 0.5rem; color: #dbeafe;">{preview}...</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


if __name__ == "__main__":
    main()
