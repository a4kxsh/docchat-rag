import os
import time
from pathlib import Path
import faiss
import numpy as np
import streamlit as st
from dotenv import load_dotenv, set_key
from google import genai
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

ENV_PATH = Path(__file__).parent / ".env"
load_dotenv(dotenv_path=ENV_PATH)

st.set_page_config(
    page_title="DocChat AI",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Apple-Inspired Clean UI Styling ---
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: -apple-system, BlinkMacSystemFont, "Plus Jakarta Sans", "Segoe UI", sans-serif !important;
    }

    .stApp {
        background-color: #F5F5F7;
        color: #1D1D1F;
    }

    /* Hide default Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header[data-testid="stHeader"] {
        background: rgba(245, 245, 247, 0.8);
        backdrop-filter: blur(12px);
    }

    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #E5E5EA;
    }

    /* Hero Header Card */
    .hero-card {
        background: #FFFFFF;
        border-radius: 20px;
        padding: 24px 28px;
        box-shadow: 0 4px 24px rgba(0, 0, 0, 0.04);
        border: 1px solid rgba(0, 0, 0, 0.05);
        margin-bottom: 18px;
    }
    .hero-title {
        font-size: 28px;
        font-weight: 700;
        letter-spacing: -0.5px;
        color: #1D1D1F;
        margin: 0 0 6px 0;
    }
    .hero-subtitle {
        font-size: 15px;
        color: #6E6E73;
        margin: 0;
        line-height: 1.45;
    }

    /* Status / Doc Pill */
    .doc-pill {
        display: inline-flex;
        align-items: center;
        gap: 10px;
        background: #FFFFFF;
        border: 1px solid #E5E5EA;
        border-radius: 999px;
        padding: 8px 16px;
        font-size: 13px;
        font-weight: 500;
        color: #1D1D1F;
        box-shadow: 0 2px 8px rgba(0,0,0,0.03);
        margin-bottom: 14px;
    }

    /* Apple-style Primary Buttons */
    div.stButton > button {
        background-color: #FFFFFF;
        color: #1D1D1F;
        border: 1px solid #D2D2D7;
        border-radius: 999px;
        padding: 8px 16px;
        font-weight: 500;
        font-size: 13.5px;
        transition: all 0.2s ease;
        box-shadow: 0 1px 3px rgba(0,0,0,0.03);
    }
    div.stButton > button:hover {
        background-color: #0071E3;
        color: #FFFFFF;
        border-color: #0071E3;
        transform: translateY(-1px);
        box-shadow: 0 4px 12px rgba(0, 113, 227, 0.25);
    }

    /* Chat messages */
    div[data-testid="stChatMessage"] {
        background-color: #FFFFFF;
        border-radius: 16px;
        padding: 14px 18px;
        margin-bottom: 10px;
        border: 1px solid rgba(0, 0, 0, 0.05);
        box-shadow: 0 2px 10px rgba(0, 0, 0, 0.02);
    }

    /* File uploader */
    section[data-testid="stFileUploader"] {
        background-color: #FFFFFF;
        border-radius: 16px;
        padding: 12px;
        border: 1px dashed #C7C7CC;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_embedding_model():
    """Load local sentence-transformer model once and cache it."""
    return SentenceTransformer("all-MiniLM-L6-v2")


def save_api_key_locally(key: str):
    """Persist API key in local .env file (excluded from git) and session state."""
    clean_key = key.strip().strip('"').strip("'")
    st.session_state["runtime_api_key"] = clean_key
    try:
        if not ENV_PATH.exists():
            ENV_PATH.touch()
        set_key(str(ENV_PATH), "GEMINI_API_KEY", clean_key)
    except Exception:
        pass
    os.environ["GEMINI_API_KEY"] = clean_key


def get_saved_api_key() -> str:
    if st.session_state.get("runtime_api_key"):
        return st.session_state["runtime_api_key"].strip().strip('"').strip("'")
    env_key = os.getenv("GEMINI_API_KEY", "").strip().strip('"').strip("'")
    if env_key:
        return env_key
    try:
        return str(st.secrets.get("GEMINI_API_KEY", "")).strip().strip('"').strip("'")
    except Exception:
        return ""


def extract_chunks_from_pdf(uploaded_file, chunk_size=700, overlap=120):
    """Extract text page by page from PDF and split into overlapping chunks."""
    reader = PdfReader(uploaded_file)
    total_pages = len(reader.pages)
    chunks = []
    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        text = " ".join(text.split())
        if not text:
            continue
        start = 0
        while start < len(text):
            end = start + chunk_size
            chunks.append({"text": text[start:end], "page": page_num})
            if end >= len(text):
                break
            start += chunk_size - overlap
    return chunks, total_pages


def build_faiss_index(chunks, embed_model):
    """Convert text chunks to normalized embeddings and store in a FAISS index."""
    texts = [c["text"] for c in chunks]
    embeddings = embed_model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
    embeddings = np.asarray(embeddings, dtype="float32")
    faiss.normalize_L2(embeddings)

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    return index


def retrieve_top_chunks(query, chunks, index, embed_model, top_k=4):
    """Find the top_k most relevant chunks for the user's question."""
    query_vec = embed_model.encode([query], convert_to_numpy=True)
    query_vec = np.asarray(query_vec, dtype="float32")
    faiss.normalize_L2(query_vec)

    scores, indices = index.search(query_vec, min(top_k, len(chunks)))
    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx != -1:
            results.append({
                "text": chunks[idx]["text"],
                "page": chunks[idx]["page"],
                "score": float(score),
            })
    return results


def sample_document_chunks(chunks, max_samples=8):
    """Evenly sample chunks across the entire PDF for whole-document summaries."""
    if len(chunks) <= max_samples:
        return [{**c, "score": 1.0} for c in chunks]
    step = len(chunks) / max_samples
    sampled = [chunks[int(i * step)] for i in range(max_samples)]
    return [{**c, "score": 1.0} for c in sampled]


def call_gemini(prompt: str, api_key: str) -> str:
    """Call Gemini API with automatic retry and model fallback on 404/503."""
    client = genai.Client(api_key=api_key)
    models_to_try = [
        "gemini-3.5-flash-lite",
        "gemini-2.5-flash-lite",
        "gemini-2.0-flash",
        "gemini-flash-latest",
    ]
    last_error = None
    for model_name in models_to_try:
        for attempt in range(2):
            try:
                response = client.models.generate_content(model=model_name, contents=prompt)
                if response and getattr(response, "text", None):
                    return response.text
            except Exception as exc:
                last_error = exc
                err_str = str(exc).lower()
                if "api_key_invalid" in err_str or "401" in err_str or "403" in err_str:
                    raise RuntimeError("Invalid API key. Please update your Gemini API key in the sidebar.") from exc
                if "503" in err_str or "unavailable" in err_str or "overloaded" in err_str or "high demand" in err_str:
                    time.sleep(1)
                    continue
                if "404" in err_str or "not_found" in err_str:
                    break
                if "429" in err_str or "quota" in err_str or "resource_exhausted" in err_str:
                    break
                raise RuntimeError(f"Could not generate a response: {exc}") from exc
    raise RuntimeError(f"All Gemini models are busy right now. Please try again in a few seconds. ({last_error})")


def answer_question(query: str, chunks, index, embed_model, api_key: str, top_k: int, is_summary=False):
    """Retrieve context and generate a grounded answer."""
    summary_keywords = ("summarize", "summary", "overview", "what is this pdf about", "explain this document")
    use_whole_doc = is_summary or any(kw in query.lower() for kw in summary_keywords)

    if use_whole_doc:
        retrieved = sample_document_chunks(chunks, max_samples=8)
    else:
        retrieved = retrieve_top_chunks(query, chunks, index, embed_model, top_k=top_k)

    context_block = "\n\n".join(f"[Page {item['page']}] {item['text']}" for item in retrieved)
    prompt = f"""You are DocChat AI, a friendly and clear document assistant for everyday users.
Answer the user's request clearly in simple, easy-to-understand language using ONLY the context below.
Cite page numbers like (Page X) where helpful.
If the answer is not in the context, say: "I couldn't find that in the uploaded PDF."

Context:
{context_block}

User Request: {query}
Answer:"""

    answer = call_gemini(prompt, api_key)
    return answer, retrieved


# --- Sidebar ---
with st.sidebar:
    st.markdown("### ⚙️ Controls")
    saved_key = get_saved_api_key()

    if saved_key:
        st.success("API Key saved securely ✓")
        with st.expander("Change API Key"):
            new_key = st.text_input("New Gemini API Key", type="password", placeholder="Paste new key...")
            if st.button("Save New Key", use_container_width=True):
                if new_key.strip():
                    save_api_key_locally(new_key)
                    st.success("Updated!")
                    st.rerun()
    else:
        st.info("One-time setup: enter your free Google Gemini API key.")
        first_key = st.text_input("Gemini API Key", type="password", placeholder="Paste key from Google AI Studio")
        st.caption("Get a free key at [Google AI Studio](https://aistudio.google.com/apikey).")
        if st.button("Save Key", use_container_width=True):
            if first_key.strip():
                save_api_key_locally(first_key)
                st.success("Saved! You won't need to enter it again.")
                st.rerun()
            else:
                st.warning("Please paste a valid key first.")

    st.divider()
    top_k = st.slider("Detail level (chunks)", min_value=2, max_value=6, value=4)

    if st.session_state.get("messages"):
        chat_export = "\n\n".join(
            f"{'You' if m['role'] == 'user' else 'DocChat AI'}: {m['content']}"
            for m in st.session_state.messages
        )
        st.download_button(
            "⬇️ Download Chat Notes",
            data=chat_export,
            file_name="docchat_notes.txt",
            mime="text/plain",
            use_container_width=True,
        )
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

# --- Main Hero ---
st.markdown(
    """
    <div class="hero-card">
        <div class="hero-title">DocChat AI</div>
        <p class="hero-subtitle">Upload any PDF and get instant, simple answers with exact page citations — powered by local vector search &amp; Gemini.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

active_key = get_saved_api_key()
if not active_key:
    st.warning("👈 Please complete the one-time API key setup in the left sidebar to start chatting.")

uploaded_pdf = st.file_uploader("Drop your PDF here", type=["pdf"], label_visibility="collapsed")

if uploaded_pdf is not None:
    if "pdf_name" not in st.session_state or st.session_state.pdf_name != uploaded_pdf.name:
        with st.spinner("Reading your PDF and preparing smart search..."):
            embed_model = load_embedding_model()
            chunks, total_pages = extract_chunks_from_pdf(uploaded_pdf)
            if not chunks:
                st.error("This PDF appears to be scanned images without selectable text. Please try a text-based PDF.")
                st.stop()
            index = build_faiss_index(chunks, embed_model)
            st.session_state.pdf_name = uploaded_pdf.name
            st.session_state.total_pages = total_pages
            st.session_state.chunks = chunks
            st.session_state.index = index
            st.session_state.messages = []

    st.markdown(
        f'<div class="doc-pill">📄 <strong>{st.session_state.pdf_name}</strong> &nbsp;•&nbsp; '
        f'{st.session_state.total_pages} pages &nbsp;•&nbsp; {len(st.session_state.chunks)} indexed sections</div>',
        unsafe_allow_html=True,
    )

    # Quick Action Buttons for non-tech users
    col1, col2, col3 = st.columns(3)
    quick_prompt = None
    with col1:
        if st.button("✨ Simple Summary", use_container_width=True):
            quick_prompt = ("Give a clear, easy-to-understand summary of this document in simple words.", True)
    with col2:
        if st.button("📌 Key Takeaways", use_container_width=True):
            quick_prompt = ("List the 5 most important takeaways or findings from this document as simple bullet points.", True)
    with col3:
        if st.button("❓ Suggest Questions", use_container_width=True):
            quick_prompt = ("Suggest 4 useful questions a reader could ask about this document.", True)

    # Render chat history
    for msg in st.session_state.get("messages", []):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_query = st.chat_input("Ask anything about your PDF...")

    pending_query = None
    is_summary_req = False
    if quick_prompt:
        pending_query, is_summary_req = quick_prompt
    elif user_query:
        pending_query = user_query

    if pending_query:
        if not active_key:
            st.error("Please add your Gemini API key in the left sidebar first.")
            st.stop()

        st.session_state.messages.append({"role": "user", "content": pending_query})
        with st.chat_message("user"):
            st.markdown(pending_query)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    embed_model = load_embedding_model()
                    answer, retrieved = answer_question(
                        pending_query,
                        st.session_state.chunks,
                        st.session_state.index,
                        embed_model,
                        active_key,
                        top_k=top_k,
                        is_summary=is_summary_req,
                    )
                    st.markdown(answer)
                    pages_used = sorted({item["page"] for item in retrieved})
                    with st.expander(f"📚 Sources used (Pages {', '.join(map(str, pages_used))})"):
                        for i, item in enumerate(retrieved, start=1):
                            st.markdown(f"**Snippet {i} — Page {item['page']}** (Match: `{item['score']:.2f}`)")
                            st.caption(item["text"])
                except Exception as exc:
                    answer = f"⚠️ {exc}"
                    st.error(answer)

        st.session_state.messages.append({"role": "assistant", "content": answer})
else:
    st.markdown(
        """
        <div style="text-align:center; padding: 36px 20px; color: #6E6E73;">
            <p style="font-size: 16px; margin-bottom: 6px;">Upload any PDF above to begin</p>
            <p style="font-size: 13.5px;">Works great with project reports, study notes, resumes, and research papers.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
