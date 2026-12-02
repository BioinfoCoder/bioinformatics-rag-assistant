
import chromadb

from sentence_transformers import SentenceTransformer
from .config import settings


class BioinformaticsRetriever:

    def __init__(self):

        # Load the embedding model using CPU.
        self.embedding_model = SentenceTransformer(
            settings.embedding_model,
            device="cpu"
        )

        # Connect to persistent ChromaDB.
        self.client = chromadb.PersistentClient(
            path=str(settings.chroma_dir)
        )

        # Create or access the vector collection.
        self.collection = self.client.get_or_create_collection(
            name=settings.collection_name,
            metadata={"hnsw:space": "cosine"}
        )

    def add_chunks(self, chunks: list[dict], batch_size: int = 16):
        """
        Generate embeddings and store document chunks
        in ChromaDB using small batches.
        """

        if not chunks:
            return

        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")

        for start in range(0, len(chunks), batch_size):

            batch = chunks[start:start + batch_size]

            texts = [
                item["text"] for item in batch
            ]

            # Generate embeddings.
            embeddings = self.embedding_model.encode(
                texts,
                normalize_embeddings=True,
                batch_size=batch_size,
                show_progress_bar=False
            ).tolist()

            # Store embeddings, original text and metadata.
            self.collection.upsert(
                ids=[
                    item["id"] for item in batch
                ],
                documents=texts,
                metadatas=[
                    item["metadata"] for item in batch
                ],
                embeddings=embeddings
            )

            print(
                f"Stored {min(start + len(batch), len(chunks))}"
                f"/{len(chunks)} chunks"
            )

    def search(
        self,
        query: str,
        top_k: int | None = None
    ) -> list[dict]:
        """
        Convert a question into an embedding and
        retrieve the most similar document chunks.
        """

        query = query.strip()

        if not query:
            return []

        total_chunks = self.collection.count()

        if total_chunks == 0:
            return []

        number_of_results = (
            settings.top_k if top_k is None else top_k
        )

        if number_of_results < 1:
            raise ValueError("top_k must be at least 1")

        # Embed the user's question.
        query_embedding = self.embedding_model.encode(
            [query],
            normalize_embeddings=True
        ).tolist()

        # Search ChromaDB.
        result = self.collection.query(
            query_embeddings=query_embedding,
            n_results=min(number_of_results, total_chunks),
            include=[
                "documents",
                "metadatas",
                "distances"
            ]
        )

        hits = []

        for doc, meta, distance in zip(
            result["documents"][0],
            result["metadatas"][0],
            result["distances"][0]
        ):

            distance = float(distance)

            hits.append({
                "text": doc,
                "metadata": meta,
                "distance": distance,
                "relevance": max(0.0, 1.0 - distance)
            })

        return hits

    def reset(self):
        """
        Delete and recreate the ChromaDB collection.
        """

        self.client.delete_collection(
            settings.collection_name
        )

        self.collection = self.client.get_or_create_collection(
            name=settings.collection_name,
            metadata={"hnsw:space": "cosine"}
        )
