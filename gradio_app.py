
import gradio as gr

from bio_rag.pipeline import ask


# Chatbot response function
def respond(message, history):

    try:
        result = ask(message)

        if isinstance(result, dict):
            answer = result["answer"]
            sources = result.get("sources", [])
        else:
            answer = str(result)
            sources = []

        if sources:
            answer += "\n\n### Retrieved Sources\n"

            for source in sources:
                answer += f"- {source}\n"

        return answer

    except Exception as e:
        return f"An error occurred: {str(e)}"


# Example questions
examples = [
    "What is RNA sequencing?",
    "Explain differential gene expression.",
    "What is Harmony integration in Seurat?",
    "Explain multi-omics data integration.",
    "What is gene set enrichment analysis?"
]


# Build Gradio interface
demo = gr.ChatInterface(
    fn=respond,
    title="🧬 Bioinformatics RAG Assistant",
    description=(
        "Your AI research companion for genomics, "
        "transcriptomics, RNA-seq, and multi-omics."
    ),
    examples=examples,
    textbox=gr.Textbox(
        placeholder="Ask your bioinformatics question...",
        container=False
    ),
    chatbot=gr.Chatbot(height=520)
)


if __name__ == "__main__":
    demo.launch()


