"""
Streamlit user interface for the Advanced RAG project.

Run it with:
    streamlit run app.py

This file is only about the interface: showing buttons, collecting input and
printing results. All the RAG logic lives in the `src/` package, so you can
read the pipeline without wading through UI code.

Streamlit reruns this whole script from top to bottom on every click, which is
why anything we want to keep (the chat history, the loaded pipeline) is stored
in `st.session_state`.
"""

import logging

import streamlit as st

import config
from src.indexing import (
    build_index,
    clear_index,
    index_exists,
    index_summary,
    update_index,
)
from src.ingestion import SUPPORTED_EXTENSIONS, load_documents_from_folder
from src.memory import add_exchange, clear_memory, create_memory
from src.rag_pipeline import answer_question, load_pipeline
from src.reranking import reranker_status

# Show our own INFO messages, but keep third-party libraries (httpx, faiss,
# openai) at WARNING so the terminal stays readable during a demo.
logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
logging.getLogger("src").setLevel(logging.INFO)

st.set_page_config(page_title="RAG Intelligence Studio", page_icon="🧠", layout="wide", initial_sidebar_state="expanded")

# ---------- Production UI styling ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --bg: #070b14;
    --panel: rgba(15, 23, 42, .82);
    --panel-2: rgba(17, 24, 39, .72);
    --border: rgba(148, 163, 184, .16);
    --text: #f8fafc;
    --muted: #94a3b8;
    --accent: #7c3aed;
    --accent-2: #06b6d4;
}

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background:
        radial-gradient(circle at 12% 8%, rgba(124,58,237,.18), transparent 28%),
        radial-gradient(circle at 88% 12%, rgba(6,182,212,.13), transparent 25%),
        linear-gradient(135deg, #050816 0%, #0b1120 48%, #07101b 100%);
    color: var(--text);
}

[data-testid="stHeader"] {
    background: rgba(5, 8, 22, .55);
}

.block-container {
    max-width: 1450px;
    padding-top: 1.4rem;
    padding-bottom: 5rem;
}

.hero {
    padding: 22px 28px;
    border: 1px solid var(--border);
    border-radius: 24px;
    background:
        linear-gradient(135deg, rgba(124,58,237,.17), rgba(6,182,212,.08)),
        rgba(15,23,42,.72);
    box-shadow: 0 24px 80px rgba(0,0,0,.25);
    margin-bottom: 14px;
}

.hero-kicker {
    color: #a78bfa;
    font-size: .78rem;
    font-weight: 800;
    letter-spacing: .14em;
    text-transform: uppercase;
}

.hero h1 {
    margin: 5px 0 7px;
    font-size: clamp(2rem, 4vw, 3.25rem);
    line-height: 1.05;
    font-weight: 800;
    letter-spacing: -.045em;
}

.hero p {
    margin: 0;
    color: #aebbd0;
    font-size: 1rem;
}

.badges {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 18px;
}

.badge {
    padding: 7px 11px;
    border-radius: 999px;
    border: 1px solid rgba(167,139,250,.22);
    background: rgba(124,58,237,.10);
    color: #ddd6fe;
    font-size: .76rem;
    font-weight: 600;
}

.status-card {
    padding: 16px 18px;
    border-radius: 16px;
    border: 1px solid var(--border);
    background: rgba(15,23,42,.62);
    margin: 8px 0 16px;
}

.status-dot {
    display: inline-block;
    width: 9px;
    height: 9px;
    border-radius: 50%;
    background: #22c55e;
    box-shadow: 0 0 14px rgba(34,197,94,.8);
    margin-right: 8px;
}

.empty-state {
    min-height: 360px;
    display: flex;
    flex-direction: column;
    justify-content: center;
    align-items: center;
    text-align: center;
    padding: 42px;
    border: 1px dashed rgba(148,163,184,.22);
    border-radius: 24px;
    background: rgba(15,23,42,.38);
}

.empty-icon {
    font-size: 3rem;
    margin-bottom: 10px;
}

.empty-state h3 {
    margin: 0 0 8px;
    font-size: 1.35rem;
}

.empty-state p {
    max-width: 600px;
    color: var(--muted);
    margin: 0;
}

.source-chip {
    display: inline-block;
    margin: 7px 7px 0 0;
    padding: 6px 10px;
    border-radius: 9px;
    background: rgba(30,41,59,.75);
    border: 1px solid rgba(148,163,184,.13);
    color: #cbd5e1;
    font-size: .76rem;
}

div[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #080d1a 0%, #0b1220 100%);
    border-right: 1px solid rgba(148,163,184,.10);
}

div[data-testid="stSidebar"] > div:first-child {
    padding-top: 1.25rem;
}

.stButton > button {
    border-radius: 12px;
    border: 1px solid rgba(148,163,184,.15);
    font-weight: 650;
    min-height: 42px;
    transition: all .18s ease;
}

.stButton > button:hover {
    border-color: rgba(167,139,250,.45);
    transform: translateY(-1px);
}

.stTextInput input, .stChatInput textarea {
    border-radius: 16px !important;
}

[data-testid="stChatMessage"] {
    border-radius: 18px;
    border: 1px solid rgba(148,163,184,.08);
    padding: 10px 14px;
}

[data-testid="stChatInput"] {
    background: rgba(8,13,26,.78);
    border: 1px solid rgba(148,163,184,.16);
    border-radius: 18px;
}

div[data-testid="stExpander"] {
    border: 1px solid rgba(148,163,184,.12);
    border-radius: 14px;
    background: rgba(15,23,42,.42);
}

.metric-box {
    padding: 11px 14px;
    border-radius: 15px;
    border: 1px solid var(--border);
    background: rgba(15,23,42,.55);
}

.metric-label {
    color: var(--muted);
    font-size: .72rem;
    text-transform: uppercase;
    letter-spacing: .08em;
}

.metric-value {
    font-size: 1.25rem;
    font-weight: 800;
    margin-top: 3px;
}

.footer {
    text-align: center;
    color: #64748b;
    font-size: .72rem;
    margin-top: 36px;
}
</style>

<style>
/* ===== Premium fixed app chrome ===== */
[data-testid="stAppViewContainer"] {
    scroll-behavior: smooth;
}

.top-nav {
    position: sticky;
    top: 0;
    z-index: 999;
    height: 62px;
    margin: -1.4rem 0 22px;
    padding: 0 4px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    background: rgba(5, 8, 22, .88);
    backdrop-filter: blur(18px);
    -webkit-backdrop-filter: blur(18px);
    border-bottom: 1px solid rgba(148,163,184,.10);
}

.brand {
    display: flex;
    align-items: center;
    gap: 11px;
    font-weight: 800;
    letter-spacing: -.02em;
}

.brand-icon {
    width: 34px;
    height: 34px;
    display: grid;
    place-items: center;
    border-radius: 10px;
    background: linear-gradient(135deg, #7c3aed, #06b6d4);
    box-shadow: 0 8px 24px rgba(124,58,237,.30);
}

.brand-sub {
    color: #64748b;
    font-size: .72rem;
    font-weight: 500;
}

.top-status {
    padding: 7px 11px;
    border-radius: 999px;
    background: rgba(34,197,94,.08);
    border: 1px solid rgba(34,197,94,.18);
    color: #86efac;
    font-size: .72rem;
    font-weight: 700;
}

.quick-actions {
    position: sticky;
    top: 76px;
    z-index: 100;
    margin: 0 0 18px;
}

.quick-actions > div {
    border: 1px solid rgba(148,163,184,.10);
    border-radius: 18px;
    padding: 10px;
    background: rgba(8,13,26,.72);
    backdrop-filter: blur(14px);
}

.sidebar-title {
    font-size: .72rem;
    color: #64748b;
    text-transform: uppercase;
    letter-spacing: .13em;
    font-weight: 800;
    margin: 4px 0 9px;
}

.stChatInputContainer {
    position: sticky !important;
    bottom: 0 !important;
    z-index: 500 !important;
    padding-bottom: 10px !important;
    background: linear-gradient(
        to top,
        rgba(5,8,22,.98) 55%,
        rgba(5,8,22,0)
    ) !important;
}

[data-testid="stBottomBlockContainer"] {
    background: transparent !important;
}

.main-scroll-hint {
    color: #475569;
    font-size: .68rem;
    text-align: center;
    margin: 12px 0;
}

/* Keep the sidebar compact instead of making the user scroll through it. */
section[data-testid="stSidebar"] .block-container {
    padding-top: .8rem !important;
    padding-bottom: 1rem !important;
}

section[data-testid="stSidebar"] {
    width: 320px !important;
}

/* Hide Streamlit's default top decoration. */
[data-testid="stDecoration"] {
    display: none;
}
</style>

""", unsafe_allow_html=True)



def init_session_state() -> None:
    """
    Create the session values the app needs, the first time it runs.

    Streamlit reruns the script constantly, so without this guard we would
    wipe the chat history on every single click.
    """
    if "memory" not in st.session_state:
        st.session_state.memory = create_memory()
    if "messages" not in st.session_state:
        # The pretty transcript we draw on screen. `memory` is what the LLM
        # sees; `messages` is what the user sees (it also holds the sources).
        st.session_state.messages = []
    if "pipeline" not in st.session_state:
        st.session_state.pipeline = None


def get_pipeline():
    """
    Load the retrieval pipeline once and reuse it for every question.

    Opening the vector store and building the BM25 index on every question
    would make the app feel slow, so the loaded objects are cached in the
    session.

    Returns:
        The pipeline dictionary from `load_pipeline()`, or None if the index
        is missing or could not be opened.
    """
    if st.session_state.pipeline is None:
        try:
            with st.spinner("Loading the index..."):
                st.session_state.pipeline = load_pipeline()
        except Exception as error:
            st.error(f"Could not load the index: {error}")
            return None

    return st.session_state.pipeline


def save_uploaded_files(uploaded_files) -> list:
    """
    Write files uploaded in the browser into `data/documents`.

    The LangChain loaders read from disk, so an uploaded file has to be saved
    before it can be processed. Keeping them in the same folder as the sample
    documents also means a future "Rebuild" picks them up automatically.

    Args:
        uploaded_files: Files returned by `st.file_uploader`.

    Returns:
        A list of the saved file paths.
    """
    config.DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
    saved_paths = []

    for uploaded_file in uploaded_files:
        destination = config.DOCUMENTS_DIR / uploaded_file.name
        destination.write_bytes(uploaded_file.getbuffer())
        saved_paths.append(destination)

    return saved_paths


def render_sidebar() -> bool:
    """Render the production-style control center."""
    with st.sidebar:
        st.markdown(
            """
            <div style="padding:4px 2px 18px;">
                <div style="font-size:1.35rem;font-weight:800;">🧠 RAG Intelligence</div>
                <div style="color:#94a3b8;font-size:.78rem;margin-top:3px;">
                    Document Intelligence Studio
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("### ⚙️ Runtime")
        options = ["faiss", "pinecone"]
        chosen_db = st.selectbox(
            "Vector database",
            options,
            index=options.index(config.VECTOR_DB) if config.VECTOR_DB in options else 0,
            help="FAISS runs locally. Pinecone needs an API key in your .env file.",
        )
        if chosen_db != config.VECTOR_DB:
            config.VECTOR_DB = chosen_db
            st.session_state.pipeline = None

        with st.expander("Advanced settings", expanded=False):
            for name, value in config.describe_settings().items():
                st.caption(f"**{name}:** {value}")
            st.caption(f"**Reranker:** {reranker_status()}")

        st.divider()
        render_document_management()

        st.divider()
        st.markdown("### 💬 Conversation")
        if st.button("🧹 Clear conversation", width="stretch"):
            clear_memory(st.session_state.memory)
            st.session_state.messages = []
            st.rerun()

        show_debug = st.toggle(
            "🔍 Show retrieval details",
            value=False,
            help="Inspect query generation, retrieval, reranking and final context.",
        )

        st.markdown(
            '<div class="footer">Advanced RAG • Production UI<br>Built for intelligent document search</div>',
            unsafe_allow_html=True,
        )

    return show_debug


def render_document_management() -> None:
    """Render document upload and indexing controls."""
    st.markdown("### 📄 Knowledge Base")

    if index_exists():
        summary = index_summary()
        st.markdown(
            f"""
            <div class="status-card">
                <div><span class="status-dot"></span><b>Knowledge base ready</b></div>
                <div style="color:#94a3b8;font-size:.78rem;margin-top:7px;">
                    {len(summary['files'])} document(s) · {summary['children']} indexed chunks
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        with st.expander("📚 Indexed documents", expanded=False):
            for filename in summary["files"]:
                st.caption(f"• {filename}")
    else:
        st.info("Your knowledge base is empty. Upload documents to get started.")

    uploaded_files = st.file_uploader(
        "Add documents",
        type=[extension.lstrip(".") for extension in sorted(SUPPORTED_EXTENSIONS)],
        accept_multiple_files=True,
        help="Upload PDF, DOCX, TXT and other supported document formats.",
        label_visibility="collapsed",
    )

    if uploaded_files:
        st.caption(f"📎 {len(uploaded_files)} file(s) selected")
        if st.button("✨ Save & Index Documents", width="stretch", type="primary"):
            try:
                saved = save_uploaded_files(uploaded_files)
                with st.spinner("Processing documents and updating knowledge base..."):
                    documents = load_documents_from_folder(config.DOCUMENTS_DIR)
                    stats = update_index(documents)

                st.session_state.pipeline = None

                if "added_children" in stats:
                    st.success(
                        f"Indexed {len(saved)} file(s) • "
                        f"{stats['added_children']} new chunks added."
                    )
                else:
                    st.success(f"Indexed {len(saved)} file(s) successfully.")
                st.rerun()
            except Exception as error:
                st.error(f"Indexing failed: {error}")

    with st.expander("🛠️ Index maintenance", expanded=False):
        col1, col2 = st.columns(2)
        with col1:
            if st.button("🔨 Rebuild", width="stretch"):
                run_build()
        with col2:
            if st.button("➕ Update", width="stretch"):
                run_update()

        if st.button("🗑️ Clear knowledge base", width="stretch"):
            clear_index()
            st.session_state.pipeline = None
            st.success("Knowledge base cleared.")
            st.rerun()


def run_build() -> None:
    """
    Rebuild the whole index from everything in `data/documents`.

    Shows a spinner while OpenAI embeds the chunks, because this is the one
    step that can take a while (and costs a few cents).
    """
    try:
        with st.spinner("Loading documents, chunking and embedding..."):
            documents = load_documents_from_folder(config.DOCUMENTS_DIR)
            stats = build_index(documents)

        st.session_state.pipeline = None
        st.success(
            f"Indexed {stats['documents']} pages -> {stats['parents']} parent chunks "
            f"-> {stats['children']} child chunks."
        )
    except Exception as error:
        st.error(f"Build failed: {error}")


def run_update() -> None:
    """
    Add any new documents to the existing index without rebuilding it.

    Chunks that were already indexed are detected by their id and skipped, so
    clicking this twice does not create duplicates.
    """
    try:
        with st.spinner("Adding new documents to the index..."):
            documents = load_documents_from_folder(config.DOCUMENTS_DIR)
            stats = update_index(documents)

        st.session_state.pipeline = None
        if "added_children" in stats:
            st.success(
                f"Added {stats['added_children']} new chunks "
                f"(skipped {stats['skipped_children']} already indexed)."
            )
        else:
            st.success(f"Built a new index with {stats['children']} chunks.")
    except Exception as error:
        st.error(f"Update failed: {error}")


def render_debug_panel(debug: dict) -> None:
    """
    Show what happened inside the pipeline for this question.

    This is the main teaching feature of the app: a learner can watch the
    candidate list shrink and reorder as it moves through hybrid retrieval,
    reranking and refinement.

    Args:
        debug: The "debug" dictionary returned by `answer_question`.
    """
    with st.expander("🔍 Retrieval details", expanded=False):
        st.markdown("**1. Original query**")
        st.write(debug["original_query"])

        st.markdown("**2. Generated queries (multi-query retrieval)**")
        for query in debug["generated_queries"]:
            st.write(f"- {query}")

        st.markdown(
            f"**3. Retrieved candidates after hybrid search "
            f"({len(debug['retrieved'])} chunks)**"
        )
        show_chunks(debug["retrieved"])

        st.markdown(
            f"**4. After cross-encoder reranking ({len(debug['reranked'])} chunks)**"
        )
        show_chunks(debug["reranked"])

        st.markdown(
            f"**5. Final context sent to the LLM ({len(debug['final_context'])} chunks)**"
        )
        show_chunks(debug["final_context"])


def show_chunks(chunks: list, limit: int = 5) -> None:
    """
    Print a short preview of a list of chunks in the debug panel.

    Args:
        chunks: Summary dictionaries with "source", "score" and "preview".
        limit: Maximum number of chunks to print, to keep the panel readable.
    """
    if not chunks:
        st.caption("_(none)_")
        return

    for number, chunk in enumerate(chunks[:limit], start=1):
        score = f" · score {chunk['score']}" if chunk["score"] is not None else ""
        st.caption(f"{number}. **{chunk['source']}**{score}")
        st.text(chunk["preview"][:300])

    if len(chunks) > limit:
        st.caption(f"_...and {len(chunks) - limit} more_")


def render_sources(sources: list) -> None:
    """
    Print the citation list underneath an answer.

    Args:
        sources: Citation strings such as "handbook.pdf - Page 4".
    """
    if not sources:
        return

    lines = [f"{number}. {source}" for number, source in enumerate(sources, start=1)]
    st.markdown("**📎 Sources**")
    st.markdown("".join(f'<span class="source-chip">📄 {source}</span>' for source in sources), unsafe_allow_html=True)


def main() -> None:
    """Render the RAG Intelligence Studio."""
    init_session_state()


    st.markdown(
        """
        <div class="top-nav">
            <div class="brand">
                <div class="brand-icon">🧠</div>
                <div>
                    <div>RAG Intelligence Studio</div>
                    <div class="brand-sub">Advanced Document Intelligence</div>
                </div>
            </div>
            <div class="top-status">● SYSTEM ONLINE</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    summary = index_summary() if index_exists() else {"children": 0, "files": []}


    if index_exists():
        qa1, qa2, qa3 = st.columns([1.35, 1.35, 1])
        st.markdown('<div class="quick-actions">', unsafe_allow_html=True)
        with qa1:
            st.caption("📚 Knowledge base")
            st.write(f"**{len(summary['files'])}** documents · **{summary['children']}** chunks")
        with qa2:
            st.caption("⚡ Retrieval")
            st.write("**Hybrid + Reranking**")
        with qa3:
            st.caption("🟢 Status")
            st.write("**Ready to answer**")
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown(
        """
        <div class="hero">
            <div class="hero-kicker">Enterprise Document Intelligence</div>
            <h1>Ask your documents.<br>Get grounded answers.</h1>
            <p>
                A production-ready RAG workspace with hybrid retrieval,
                multi-query search, parent-child chunks, reranking and context refinement.
            </p>
            <div class="badges">
                <span class="badge">⚡ Hybrid Retrieval</span>
                <span class="badge">🧩 Multi-Query</span>
                <span class="badge">🎯 Cross-Encoder Reranking</span>
                <span class="badge">🛡️ Grounded Answers</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    m1, m2, m3 = st.columns(3)
    with m1:
        st.markdown(
            f'<div class="metric-box"><div class="metric-label">Documents</div>'
            f'<div class="metric-value">{len(summary["files"])}</div></div>',
            unsafe_allow_html=True,
        )
    with m2:
        st.markdown(
            f'<div class="metric-box"><div class="metric-label">Indexed Chunks</div>'
            f'<div class="metric-value">{summary["children"]}</div></div>',
            unsafe_allow_html=True,
        )
    with m3:
        status = "Ready" if index_exists() else "Waiting"
        st.markdown(
            f'<div class="metric-box"><div class="metric-label">System Status</div>'
            f'<div class="metric-value">{"🟢" if index_exists() else "🟡"} {status}</div></div>',
            unsafe_allow_html=True,
        )

    st.write("")

    show_debug = render_sidebar()

    if not config.OPENAI_API_KEY:
        st.warning(
            "No OpenAI API key found. Copy `.env.example` to `.env`, add your key, "
            "then restart the app."
        )
        return

    if not index_exists():
        st.markdown(
            """
            <div class="empty-state">
                <div class="empty-icon">📚</div>
                <h3>Your knowledge base is ready for its first document</h3>
                <p>
                    Upload PDFs, DOCX or supported files from the sidebar.
                    Once indexed, this workspace becomes a conversational search
                    interface for your private documents.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    if not st.session_state.messages:
        st.markdown(
            """
            <div style="padding:28px 6px 10px;">
                <div style="color:#94a3b8;font-size:.82rem;text-transform:uppercase;
                            letter-spacing:.12em;font-weight:700;">Start a conversation</div>
                <div style="font-size:1.5rem;font-weight:750;margin-top:5px;">
                    What would you like to know?
                </div>
                <div style="color:#64748b;margin-top:5px;">
                    Ask naturally. Answers are grounded in your indexed documents.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        suggestions = [
            "Summarize the key points",
            "What are the main policies?",
            "What are the important requirements?",
        ]
        cols = st.columns(3)
        for col, suggestion in zip(cols, suggestions):
            with col:
                st.caption(f"💡 {suggestion}")

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant":
                render_sources(message.get("sources", []))
                if show_debug and message.get("debug"):
                    render_debug_panel(message["debug"])

    question = st.chat_input("Ask anything about your documents…")
    if not question:
        return

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    pipeline = get_pipeline()
    if pipeline is None:
        return

    with st.chat_message("assistant"):
        with st.spinner("Searching your knowledge base…"):
            try:
                result = answer_question(question, pipeline, st.session_state.memory)
            except Exception as error:
                st.error(f"Something went wrong: {error}")
                return

        st.markdown(result["answer"])
        render_sources(result["sources"])
        if show_debug:
            render_debug_panel(result["debug"])

    add_exchange(st.session_state.memory, question, result["answer"])
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": result["answer"],
            "sources": result["sources"],
            "debug": result["debug"],
        }
    )

    st.markdown(
        '<div class="main-scroll-hint">Grounded answers • Source-aware retrieval • Private document workspace</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()