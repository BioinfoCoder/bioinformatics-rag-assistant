
import streamlit as st

# Connect to your shared RAG pipeline
from bio_rag.pipeline import ask

st.set_page_config(
    page_title="Bioinformatics RAG Assistant",
    page_icon="🧬",
    layout="wide"
)

# ---------------- SIDEBAR ----------------

with st.sidebar:
    st.title("🧬 BioRAG Assistant")
    st.caption("Your AI-powered bioinformatics research companion")

    st.divider()

    if st.button("＋ New Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.subheader("Research Topics")

    topics = [
        "Genomics",
        "Transcriptomics",
        "RNA-seq Analysis",
        "Multi-omics",
        "Epigenetics",
        "Spatial Transcriptomics"
    ]

    for topic in topics:
        st.markdown(f"• {topic}")

    st.divider()

    st.subheader("Upload Documents")
    uploaded_file = st.file_uploader(
        "Upload a research PDF",
        type=["pdf"]
    )

    if uploaded_file:
        st.success(f"Uploaded: {uploaded_file.name}")
        st.info("Connect this section to your document ingestion pipeline.")

    st.divider()
    st.caption("Powered by RAG + LLM")

# ---------------- MAIN PAGE ----------------

st.title("Bioinformatics Research Assistant")
st.write(
    "Ask scientific questions and explore information "
    "from your bioinformatics research library."
)

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Suggested questions
st.subheader("What would you like to explore?")

suggestions = [
    "Explain RNA-seq differential expression analysis.",
    "What is the difference between Seurat and Harmony?",
    "Explain gene set enrichment analysis.",
    "How does spatial transcriptomics work?"
]

cols = st.columns(2)

for i, question in enumerate(suggestions):
    if cols[i % 2].button(question, use_container_width=True):
        st.session_state.pending_question = question

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if message.get("sources"):
            with st.expander("Retrieved sources"):
                for source in message["sources"]:
                    st.write(source)

# Process question
prompt = st.chat_input("Ask your bioinformatics question...")

if "pending_question" in st.session_state:
    prompt = st.session_state.pop("pending_question")

if prompt:
    st.session_state.messages.append({
        "role": "user",
        "content": prompt
    })

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching scientific literature..."):

            try:
                result = ask(prompt)

                # Expected backend response:
                # {"answer": "...", "sources": [...]}

                if isinstance(result, dict):
                    answer = result["answer"]
                    sources = result.get("sources", [])
                else:
                    answer = str(result)
                    sources = []

                st.markdown(answer)

                if sources:
                    with st.expander("Retrieved sources"):
                        for source in sources:
                            st.write(source)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources
                })

            except Exception as e:
                st.error(f"Unable to generate an answer: {e}")
