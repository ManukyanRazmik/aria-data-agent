import os
from typing import List, Dict, Any
import chromadb
from chromadb.utils import embedding_functions
import torch


class LocalVectorStore:
    """
    Manages local ChromaDB vector client, embedding generation,
    and hierarchical document indexing.
    """

    def __init__(
        self, persist_dir: str = "./data/chroma", collection_name: str = "aria_rag"
    ) -> None:
        self.persist_dir = persist_dir
        self.collection_name = collection_name

        # Ensure directories exist
        os.makedirs(persist_dir, exist_ok=True)

        # Initialize client
        self.client = chromadb.PersistentClient(path=persist_dir)

        # Determine device (CUDA vs CPU)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        # Initialize bi-encoder embedding function locally
        self.embedding_function = (
            embedding_functions.SentenceTransformerEmbeddingFunction(
                model_name="sentence-transformers/all-mpnet-base-v2", device=self.device
            )
        )

        # Get or create the collection
        self.collection = self.client.get_or_create_collection(
            name=collection_name, embedding_function=self.embedding_function
        )

    def add_hierarchical_documents(
        self, parents: List[Dict[str, Any]], children: List[Dict[str, Any]]
    ) -> None:
        """
        Adds parent-child documents to the vector index.
        Specifically, embeds the children, but stores the parent ID
        and parent text inside the child's metadata for easy restoration.
        """
        if not children:
            return

        # Build lookup dictionary for parents to easily map parent_id -> parent_text
        parent_lookup = {p["id"]: p["text"] for p in parents}

        ids = []
        documents = []
        metadatas = []

        for child in children:
            parent_id = child["metadata"]["parent_id"]
            parent_text = parent_lookup.get(parent_id, "")

            ids.append(child["id"])
            documents.append(child["text"])
            metadatas.append(
                {
                    "parent_id": parent_id,
                    "parent_text": parent_text,
                    "index": child["metadata"]["index"],
                    "type": "child",
                }
            )

        self.collection.add(ids=ids, documents=documents, metadatas=metadatas)

    def query_semantic(self, query: str, top_k: int = 20) -> List[Dict[str, Any]]:
        """
        Queries the vector index for semantic matches.
        Returns:
            List of results containing child text, parent text, and scores.
        """
        results = self.collection.query(query_texts=[query], n_results=top_k)

        formatted_results = []

        # Chroma returns lists of lists since it supports batch queries
        if not results or not results["ids"] or not results["ids"][0]:
            return []

        ids = results["ids"][0]
        distances = (
            results["distances"][0] if results["distances"] else [0.0] * len(ids)
        )
        documents = results["documents"][0]
        metadatas = results["metadatas"][0]

        for idx in range(len(ids)):
            metadata = metadatas[idx] or {}
            # Convert cosine distance to similarity score
            # ChromaDB cosine distance range is [0, 2] (where 0 is identical, 2 is opposite)
            # Cosine similarity = 1 - distance
            similarity = 1.0 - distances[idx]

            formatted_results.append(
                {
                    "child_id": ids[idx],
                    "child_text": documents[idx],
                    "parent_id": metadata.get("parent_id", ""),
                    "parent_text": metadata.get("parent_text", ""),
                    "score": float(similarity),
                }
            )

        return formatted_results

    def reset_collection(self) -> None:
        """Cleans out all documents from the collection."""
        self.client.delete_collection(name=self.collection_name)
        self.collection = self.client.create_collection(
            name=self.collection_name, embedding_function=self.embedding_function
        )
