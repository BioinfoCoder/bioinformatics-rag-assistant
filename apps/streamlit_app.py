
import sys
from pathlib import Path

# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

# Add the src directory to Python's import path.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(PROJECT_ROOT / "src")
)

import streamlit as st

from bio_rag.pipeline import ask, corpus_stats
from bio_rag.config import settings


# ============================================================
# 2. STREAMLIT PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Bioinformatics RAG Assistant",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# 3. CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>

    .main {
        background-color: #f7f9fc;
    }

    .block-container {
        padding-top: 2rem;
        max-width: 1200px;
    }

    .hero {
        background: linear-gradient(
            120deg,
            #102a43,
            #176b87
        );

        padding: 28px;
        border-radius: 18px;
        color: white;
        margin-bottom: 25px;
    }

    .hero h1 {
        color: white;
        font-size: 30px;
        margin-bottom: 8px;
    }

    .hero p {
        color: #d9edf4;
        font-size: 15px;
    }

    .small-note {
        color: #64748b;
        font-size: 12px;
    }

    [data-testid="stChatMessage"] {
        border-radius: 14px;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# 4. HEADER
# ============================================================

st.markdown(
    """
    <div class="hero">

        <h1>🧬 Bioinformatics Literature Assistant</h1>

        <p>
            Explore your bioinformatics research collection
            using Retrieval-Augmented Generation (RAG).
        </p>

    </div>
    """,
    unsafe_allow_html=True
)


st.info(
    "Educational scientific literature assistant. "
    "It does not provide medical diagnosis, treatment "
    "recommendations or patient-specific genetic interpretation."
)


# ============================================================
# 5. LOAD CORPUS INFORMATION
# ============================================================

@st.cache_resource
def load_corpus_information():

    return corpus_stats()


try:

    stats = load_corpus_information()

except Exception as exc:

    stats = {
        "chunks": 0,
        "documents": 0
    }

    st.error(
        f"Unable to access the ChromaDB index: {exc}"
    )


# ============================================================
# 6. SIDEBAR
# ============================================================

with st.sidebar:

    st.title("🔬 Research Workspace")

    st.caption(
        "Bioinformatics RAG Assistant"
    )

    st.divider()

    st.subheader("Knowledge Base")

    col1, col2 = st.columns(2)

    col1.metric(
        "Documents",
        stats["documents"]
    )

    col2.metric(
        "Chunks",
        stats["chunks"]
    )

    st.divider()

    st.subheader("Retrieval Settings")

    top_k = st.slider(
        "Number of passages (Top-K)",
        min_value=1,
        max_value=10,
        value=settings.top_k,
        help="Number of scientific passages retrieved for each question."
    )

    st.divider()

    st.subheader("Model Configuration")

    st.caption(
        f"Embedding model: {settings.embedding_model}"
    )

    st.caption(
        f"Language model: {settings.ollama_model}"
    )

    st.caption(
        "Vector database: ChromaDB"
    )

    st.caption(
        "Model provider: Ollama"
    )

    st.divider()

    if st.button(
        "Clear Conversation",
        use_container_width=True
    ):

        st.session_state.messages = []

        st.rerun()

    st.caption(
        "Source answers are retrieved from your indexed "
        "bioinformatics PDF collection."
    )


# ============================================================
# 7. INITIALIZE CHAT HISTORY
# ============================================================

if "messages" not in st.session_state:

    st.session_state.messages = []


# ============================================================
# 8. DISPLAY MESSAGE SOURCES
# ============================================================

def display_sources(sources):

    if not sources:
        return

    with st.expander(
        "📚 View Supporting Scientific Sources",
        expanded=False
    ):

        for source in sources:

            st.markdown(
                f"""
                **[{source['label']}]**
                
                Document: `{source['source']}`

                Page: {source['page']}
                """
            )

            st.caption(
                "Retrieved passage:"
            )

            st.write(
                source["excerpt"]
            )

            st.divider()


# ============================================================
# 9. DISPLAY PREVIOUS CONVERSATIONS
# ============================================================

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(
            message["content"]
        )

        if message["role"] == "assistant":

            if message.get("refused"):

                st.warning(
                    "The assistant abstained because the "
                    "available evidence was insufficient "
                    "or generation was unavailable."
                )

            display_sources(
                message.get("sources", [])
            )


# ============================================================
# 10. CHAT INPUT
# ============================================================

question = st.chat_input(
    "Ask a question about genomics, RNA-seq, "
    "single-cell analysis, multi-omics..."
)


# ============================================================
# 11. PROCESS USER QUESTION
# ============================================================

if question:

    # Store user message.
    st.session_state.messages.append({

        "role": "user",

        "content": question

    })

    # Display user question.
    with st.chat_message("user"):

        st.markdown(question)


    # Generate assistant response.
    with st.chat_message("assistant"):

        with st.spinner(
            "Searching scientific literature and generating an answer..."
        ):

            try:

                # Execute the complete RAG pipeline.
                result = ask(
                    question,
                    top_k=top_k
                )

                answer = result["answer"]

                sources = result["sources"]

                refused = result["refused"]

                # Display generated answer.
                st.markdown(answer)

                # Display refusal message.
                if refused:

                    st.warning(
                        "Abstention: the evidence was insufficient "
                        "or the language model could not generate "
                        "a valid cited response."
                    )

                # Display supporting scientific sources.
                display_sources(sources)

                # Save assistant response.
                st.session_state.messages.append({

                    "role": "assistant",

                    "content": answer,

                    "sources": sources,

                    "refused": refused

                })

                if "error" in result:

                    st.error(
                        f"Technical details: {result['error']}"
                    )

            except Exception as exc:

                st.error(
                    f"An error occurred while processing "
                    f"your question: {exc}"
                )


# ============================================================
# 12. FOOTER
# ============================================================

st.divider()

st.markdown(
    """
    <div class="small-note">

    Bioinformatics RAG Assistant | Python · ChromaDB ·
    Sentence Transformers · Ollama · Streamlit

    Always verify scientific claims against the original
    research publication.

    </div>
    """,
    unsafe_allow_html=True
)
