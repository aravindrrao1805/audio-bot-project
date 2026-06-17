import streamlit as st
import openai
from gtts import gTTS
import os
import time

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

openai.api_key = os.getenv("OPENAI_API_KEY")

KNOWLEDGE_BASE_DIR = "knowledge_base"

st.set_page_config(page_title="Chained Audio Bot 2026", layout="wide")
st.title("🎙️ Conversational Audio Bot")
st.caption("Architecture: Chained Pipeline (Whisper + RAG + GPT-4o + gTTS)")


# ── RAG: build vector store from knowledge_base/ ────────────────────────────

@st.cache_resource(show_spinner="📚 Indexing knowledge base...")
def build_vectorstore():
    if not os.path.exists(KNOWLEDGE_BASE_DIR):
        return None

    supported = (".txt", ".md", ".pdf")
    files = [
        f for f in os.listdir(KNOWLEDGE_BASE_DIR)
        if os.path.isfile(os.path.join(KNOWLEDGE_BASE_DIR, f))
        and f.lower().endswith(supported)
        and not f.startswith(".")
    ]

    if not files:
        return None

    documents = []
    for fname in files:
        path = os.path.join(KNOWLEDGE_BASE_DIR, fname)
        try:
            if fname.lower().endswith(".pdf"):
                loader = PyPDFLoader(path)
            else:
                loader = TextLoader(path, encoding="utf-8")
            documents.extend(loader.load())
        except Exception as e:
            st.warning(f"Could not load {fname}: {e}")

    if not documents:
        return None

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(documents)

    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    return FAISS.from_documents(chunks, embeddings)


def retrieve_context(vectorstore, query: str, k: int = 4) -> str:
    if vectorstore is None:
        return ""
    docs = vectorstore.similarity_search(query, k=k)
    return "\n\n".join(doc.page_content for doc in docs)


vectorstore = build_vectorstore()


# ── SIDEBAR ──────────────────────────────────────────────────────────────────

with st.sidebar:
    st.header("⚙️ System Configuration")
    model_choice = st.selectbox("LLM Brain", ["gpt-4o", "gpt-4o-mini"])
    temperature = st.slider("Grounding (Temperature)", 0.0, 1.0, 0.3)

    st.divider()
    st.header("📚 Knowledge Base")
    if vectorstore is not None:
        kb_files = [
            f for f in os.listdir(KNOWLEDGE_BASE_DIR)
            if os.path.isfile(os.path.join(KNOWLEDGE_BASE_DIR, f)) and not f.startswith(".")
        ]
        st.success(f"{len(kb_files)} document(s) indexed")
        for f in kb_files:
            st.caption(f"• {f}")
    else:
        st.warning("No documents found in knowledge_base/")
        st.caption("Add .txt, .md, or .pdf files and restart.")

    if st.button("🔄 Reload Knowledge Base"):
        st.cache_resource.clear()
        st.rerun()

    st.divider()
    st.header("📊 Performance Metrics")
    st.info("Target TTFA: < 1.0s (Chained Architecture Baseline)")
    st.metric("Whisper WER Target", "7.4%", delta="-2.1% vs V2")


# ── MAIN PIPELINE ─────────────────────────────────────────────────────────────

audio_value = st.audio_input("Speak to the AI Assistant")

if audio_value:
    start_time = time.time()

    # A. ASR: Whisper transcription
    with st.status("👂 Listening and Transcribing...", expanded=True):
        with open("temp_input.wav", "wb") as f:
            f.write(audio_value.read())

        transcript_response = openai.audio.transcriptions.create(
            model="whisper-1",
            file=open("temp_input.wav", "rb")
        )
        user_text = transcript_response.text
        st.write(f"**User said:** {user_text}")

    # B. RAG: retrieve relevant context
    with st.status("🔍 Searching knowledge base...", expanded=True):
        context = retrieve_context(vectorstore, user_text)
        if context:
            st.write("**Relevant context retrieved.**")
            with st.expander("View retrieved context"):
                st.write(context)
        else:
            st.write("No knowledge base context — answering from model knowledge.")

    # C. LLM: GPT-4o with RAG context injected
    with st.status("🧠 Reasoning...", expanded=True):
        if context:
            system_prompt = (
                "You are a professional assistant. Answer the user's question using "
                "the context provided below. If the context does not cover the question, "
                "say so clearly and answer from your general knowledge. Be concise.\n\n"
                f"Context:\n{context}"
            )
        else:
            system_prompt = "You are a professional assistant. Be concise."

        response = openai.chat.completions.create(
            model=model_choice,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_text}
            ],
            temperature=temperature
        )
        ai_text = response.choices[-1].message.content
        st.write(f"**AI Response:** {ai_text}")

    # D. TTS: gTTS vocalization
    with st.status("🗣️ Synthesizing Voice...", expanded=True):
        tts = gTTS(text=ai_text, lang='en')
        tts.save("ai_response.mp3")

        ttfa = round(time.time() - start_time, 2)
        st.audio("ai_response.mp3", autoplay=True)

    # ── PERFORMANCE REPORT ────────────────────────────────────────────────────
    st.divider()
    col1, col2, col3 = st.columns(3)
    col1.metric("Measured TTFA", f"{ttfa}s")
    col2.metric("Architecture", "Chained + RAG")
    col3.metric("RAG Context", "Yes" if context else "No")

    if ttfa > 1.0:
        st.warning("⚠️ High Latency detected. Consider moving to Native S2S for sub-250ms performance.")
