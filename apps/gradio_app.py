import sys
from pathlib import Path

import gradio as gr


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

# Get the main project directory.
PROJECT_ROOT = Path(__file__).resolve().parent

# Add src directory to Python import path.
SRC_PATH = PROJECT_ROOT / "src"

if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

# Import the existing RAG backend.
from bio_rag.pipeline import ask, corpus_stats
from bio_rag.config import settings


# ============================================================
# 2. LOAD CORPUS STATISTICS
# ============================================================

def load_corpus_stats():

    try:
        stats = corpus_stats()

        documents = stats.get("documents", 0)
        chunks = stats.get("chunks", 0)

        return documents, chunks, None

    except Exception as exc:

        print(f"Corpus statistics error: {exc}")

        return 0, 0, str(exc)


documents_count, chunks_count, corpus_error = (
    load_corpus_stats()
)


# ============================================================
# 3. FORMAT SCIENTIFIC SOURCES
# ============================================================

def format_response(result):

    if not isinstance(result, dict):

        return str(result)

    answer = result.get(
        "answer",
        "No answer was generated."
    )

    sources = result.get(
        "sources",
        []
    )

    refused = result.get(
        "refused",
        False
    )

    response = answer

    # --------------------------------------------------------
    # REFUSAL STATUS
    # --------------------------------------------------------

    if refused:

        response += (
            "\n\n---\n"
            "**Evidence status:** The assistant abstained "
            "because sufficient supporting evidence was "
            "unavailable or generation failed."
        )

    # --------------------------------------------------------
    # SCIENTIFIC SOURCES
    # --------------------------------------------------------

    if sources:

        response += (
            "\n\n---\n"
            "### 📚 Supporting scientific sources\n"
        )

        for index, source in enumerate(sources, start=1):

            if not isinstance(source, dict):
                continue

            label = source.get("label", index)

            source_name = source.get(
                "source",
                "Unknown document"
            )

            page = source.get(
                "page",
                "Not specified"
            )

            excerpt = source.get(
                "excerpt",
                "No excerpt available."
            )

            response += (
                f"\n**[{label}] {source_name}**\n\n"
                f"**Page:** {page}\n\n"
                f"> {str(excerpt)[:600]}\n"
            )

            distance = source.get("distance")

            if distance is not None:

                try:

                    response += (
                        f"\n**Cosine distance:** "
                        f"{float(distance):.4f}\n"
                    )

                except (ValueError, TypeError):
                    pass

        response += (
            "\n*Please verify scientific claims "
            "against the original publications.*"
        )

    return response


# ============================================================
# 4. RAG CHATBOT RESPONSE
# ============================================================

def respond(message):

    message = (message or "").strip()

    if not message:

        return "Please enter a scientific question."

    try:

        print(f"\nUser question: {message}")

        # Retrieve relevant passages and generate an answer.
        result = ask(
            message,
            top_k=settings.top_k
        )

        # Format answer and source citations.
        answer = format_response(result)

        print("RAG response generated successfully.")

        return answer

    except Exception as exc:

        print(f"RAG error: {exc}")

        return (
            "I encountered an error while processing "
            "your question.\n\n"
            "Please check:\n"
            "- Is Ollama running?\n"
            "- Is your language model available?\n"
            "- Is ChromaDB initialized?\n"
            "- Is your document collection indexed?\n\n"
            f"Technical details: {exc}"
        )


# ============================================================
# 5. CHAT HISTORY MANAGEMENT
# ============================================================

def chat_response(message, history):

    """
    Process a new user message and preserve chat history.

    Gradio 6 uses message dictionaries containing:
    role and content.
    """

    message = (message or "").strip()

    history = list(history or [])

    if not message:

        return history

    # Add user message.
    history.append({
        "role": "user",
        "content": message
    })

    # Generate the RAG answer.
    answer = respond(message)

    # Add assistant response.
    history.append({
        "role": "assistant",
        "content": answer
    })

    return history


# ============================================================
# 6. CUSTOM CSS
# ============================================================

custom_css = """

.gradio-container {
    max-width: 1150px !important;
    margin: auto !important;
}

footer {
    display: none !important;
}

#main-title {
    text-align: center;
}

#main-description {
    text-align: center;
}

#chatbot {
    border-radius: 15px;
}

#send-button {
    min-width: 120px;
}

#clear-button {
    min-width: 120px;
}

"""


# ============================================================
# 7. CREATE GRADIO APPLICATION
# ============================================================

with gr.Blocks(

    theme=gr.themes.Soft(
        primary_hue="blue",
        secondary_hue="teal"
    ),

    css=custom_css,

    title="Bioinformatics RAG Assistant"

) as demo:

    # ========================================================
    # HEADER
    # ========================================================

    gr.Markdown(
        """
        # 🧬 Bioinformatics RAG Assistant
        """,
        elem_id="main-title"
    )

    gr.Markdown(
        """
        ### AI-powered scientific literature assistant

        Explore genomics, transcriptomics, RNA-seq,
        single-cell analysis, spatial transcriptomics,
        and multi-omics using your indexed research documents.
        """,
        elem_id="main-description"
    )

    gr.Markdown("---")

    # ========================================================
    # KNOWLEDGE BASE INFORMATION
    # ========================================================

    gr.Markdown("## 📊 Knowledge Base Overview")

    with gr.Row():

        with gr.Column():

            gr.Number(
                value=documents_count,
                label="Indexed Documents",
                interactive=False
            )

        with gr.Column():

            gr.Number(
                value=chunks_count,
                label="Indexed Passages",
                interactive=False
            )

        with gr.Column():

            gr.Textbox(
                value="ChromaDB",
                label="Vector Database",
                interactive=False
            )

    # ========================================================
    # MODEL INFORMATION
    # ========================================================

    gr.Markdown("## ⚙️ Model Configuration")

    with gr.Row():

        gr.Textbox(
            value=settings.embedding_model,
            label="Embedding Model",
            interactive=False
        )

        gr.Textbox(
            value=settings.ollama_model,
            label="Language Model",
            interactive=False
        )

    if corpus_error:

        gr.Markdown(
            f"""
            **Corpus loading warning:** {corpus_error}
            """
        )

    gr.Markdown("---")

    # ========================================================
    # EDUCATIONAL DISCLAIMER
    # ========================================================

    gr.Markdown(
        """
        > **Educational use only:** This assistant provides
        > scientific literature information. It is not intended
        > for medical diagnosis, treatment, or patient-specific
        > medical advice.
        """
    )

    # ========================================================
    # INTERACTIVE CHAT
    # ========================================================

    gr.Markdown("## 💬 Ask Your Scientific Question")

    chatbot = gr.Chatbot(

        height=520
    )

    # User input.
    msg = gr.Textbox(

        placeholder=(
            "Ask about RNA-seq, DESeq2, "
            "variant calling, Seurat..."
        ),

        label="Your scientific question",

        lines=2

    )

    # ========================================================
    # ACTION BUTTONS
    # ========================================================

    with gr.Row():

        submit_btn = gr.Button(

            "🚀 Send Question",

            variant="primary",

            elem_id="send-button"

        )

        clear_btn = gr.Button(

            "🗑️ Clear Conversation",

            variant="secondary",

            elem_id="clear-button"

        )

    # ========================================================
    # SUGGESTED SCIENTIFIC QUESTIONS
    # ========================================================

    gr.Markdown("---")

    gr.Markdown(
        "## 💡 Explore Bioinformatics Topics"
    )

    gr.Markdown(
        "Select a question to get started."
    )

    examples = [

        "What are the best practices "
        "for RNA-seq data analysis?",

        "How does DESeq2 estimate "
        "dispersion and fold changes?",

        "What are the main steps in "
        "whole-exome sequencing variant calling?",

        "What are the main analytical approaches "
        "in spatial transcriptomics?",

        "What are the major strategies for "
        "multi-omics data integration?",

        "Explain how Harmony performs "
        "batch correction in single-cell RNA-seq.",

        "What is the difference between "
        "gene expression normalization and "
        "differential expression analysis?"

    ]

    gr.Examples(

        examples=examples,

        inputs=msg

    )

    # ========================================================
    # FOOTER
    # ========================================================

    gr.Markdown("---")

    gr.Markdown(
        """
        <div style="text-align:center">

        **Bioinformatics RAG Assistant**

        Python · ChromaDB · Sentence Transformers ·
        Ollama · Gradio

        <br>

        Answers are grounded in retrieved passages
        from the indexed scientific document collection.

        </div>
        """
    )

    # ========================================================
    # EVENT HANDLERS
    # ========================================================

    # Submit question using Enter.
    msg.submit(

        fn=chat_response,

        inputs=[msg, chatbot],

        outputs=chatbot

    ).then(

        fn=lambda: "",

        outputs=msg

    )

    # Submit question using Send button.
    submit_btn.click(

        fn=chat_response,

        inputs=[msg, chatbot],

        outputs=chatbot

    ).then(

        fn=lambda: "",

        outputs=msg

    )

    # Clear conversation and input.
    clear_btn.click(

        fn=lambda: ([], ""),

        inputs=None,

        outputs=[chatbot, msg]

    )


# ============================================================
# 8. LAUNCH APPLICATION
# ============================================================

if __name__ == "__main__":

    demo.launch(

        server_name="127.0.0.1",

        server_port=7860,

        share=False,

        show_error=True

    )
