from .retrieval import BioinformaticsRetriever
from .generation import answer_from_context

_retriever = None

def get_retriever():
    global _retriever
    if _retriever is None:
        _retriever = BioinformaticsRetriever()
    return _retriever

def ask(question: str, top_k: int | None = None) -> dict:
    question = (question or "").strip()
    if not question:
        return {"answer": "Please enter a question.", "sources": [], "refused": True}
    retriever = get_retriever()
    hits = retriever.search(question, top_k=top_k)
    return answer_from_context(question, hits)

def corpus_stats() -> dict:

    retriever = get_retriever()

    count = retriever.collection.count()

    if count == 0:
        return {
            "chunks": 0,
            "documents": 0
        }

    sources = set()

    page_size = 1000

    for offset in range(0, count, page_size):

        data = retriever.collection.get(
            limit=page_size,
            offset=offset,
            include=["metadatas"]
        )

        for metadata in data["metadatas"]:

            if metadata and metadata.get("source"):
                sources.add(metadata["source"])

    return {
        "chunks": count,
        "documents": len(sources)
    }