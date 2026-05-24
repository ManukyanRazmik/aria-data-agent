# ruff: noqa: E402
import unittest
import logging


# Suppress external library verbose logging
logging.getLogger("chromadb").setLevel(logging.WARNING)
logging.getLogger("sentence_transformers").setLevel(logging.WARNING)
logging.getLogger("transformers").setLevel(logging.WARNING)
logging.getLogger("urllib3").setLevel(logging.WARNING)

# Globally disable tqdm progress bars during tests to keep stdout clean
try:
    import tqdm

    original_tqdm = tqdm.tqdm

    class DisabledTqdm(original_tqdm):
        def __init__(self, *args, **kwargs):
            kwargs["disable"] = True
            super().__init__(*args, **kwargs)

    tqdm.tqdm = DisabledTqdm
except Exception:
    pass

# Import RAG components
from aria.rag.ingestion import (
    FixedSizeSlidingWindow,
    SemanticSentenceBoundary,
    ParentChildIndexer,
)
from aria.rag.vectorstore import LocalVectorStore
from aria.rag.retriever import HybridRetriever


class TestRAGPipeline(unittest.IsolatedAsyncioTestCase):

    @classmethod
    def setUpClass(cls):
        # Sample document for verification
        cls.document_text = (
            "ARIA (Autonomous Research & Intelligence Assistant) is a locally-hosted, multi-agent AI framework.\n"
            "It is designed as a training pipeline for advanced systems engineering. It runs entirely locally on open-weights.\n"
            "The system stack includes Ollama as the local engine, llama3.1:8b for reasoning, and mistral:7b for classification.\n"
            "ChromaDB acts as the vector store using all-mpnet-base-v2 embeddings. Redis OSS is utilized for semantic caching.\n"
            "Multi-agent state is managed using LangGraph core. Command tools run inside isolated Docker sandboxes.\n"
            "Local adapters are fine-tuned via Unsloth QLoRA, and the final model is exported into GGUF via Llama.cpp."
        )

        # Ingestion strategies
        cls.parent_strategy = SemanticSentenceBoundary(max_chunk_size=200)
        cls.child_strategy = FixedSizeSlidingWindow(window_size=80, overlap=20)
        cls.indexer = ParentChildIndexer(cls.parent_strategy, cls.child_strategy)

        # Parse once for use across test methods
        cls.parents, cls.children = cls.indexer.process_document(cls.document_text)

    def test_document_chunking_ingestion(self):
        """Test document chunking logic and parent-child relationship mappings."""
        self.assertTrue(len(self.parents) > 0)
        self.assertTrue(len(self.children) > 0)

        # Verify parent references exist in children
        for child in self.children:
            self.assertIsNotNone(child["metadata"]["parent_id"])
            self.assertTrue(len(child["text"]) <= 120)  # Tolerable window size bounds

        # Verify children can be matched to parent
        for child in self.children:
            parent_id = child["metadata"]["parent_id"]
            parent = next((p for p in self.parents if p["id"] == parent_id), None)
            self.assertIsNotNone(parent)

            # Substrings of child should exist in parent text
            clean_child_words = child["text"].strip().lower().split()
            clean_parent = parent["text"].strip().lower()
            # Ensure at least first few words overlap
            self.assertTrue(any(word in clean_parent for word in clean_child_words[:3]))

    async def test_vector_store_persistence(self):
        """Test indexing and persistence of hierarchical documents into ChromaDB."""
        # Initialize a test local vector store
        vector_store = LocalVectorStore(
            persist_dir="./data/chroma", collection_name="aria_test_unittest_collection"
        )
        vector_store.reset_collection()

        # Add parent-child documents
        vector_store.add_hierarchical_documents(self.parents, self.children)

        # Verify documents exist in collection
        all_docs = vector_store.collection.get()
        self.assertIsNotNone(all_docs)
        self.assertTrue(len(all_docs["ids"]) > 0)

    async def test_hybrid_retrieval_and_reranking(self):
        """Test hybrid retrieval, BM25 matching, and Cross-Encoder reranking."""
        vector_store = LocalVectorStore(
            persist_dir="./data/chroma", collection_name="aria_test_unittest_collection"
        )
        vector_store.reset_collection()
        vector_store.add_hierarchical_documents(self.parents, self.children)

        # Instantiate Retriever
        retriever = HybridRetriever(vector_store)

        # Verify BM25 index built successfully
        self.assertTrue(len(retriever.corpus_documents) > 0)

        # Run retrieval query
        query = "What database is used for vector search and what embeddings are used?"
        retrieved_docs = await retriever.retrieve(query, top_k=2)

        # Verify retrieval results
        self.assertTrue(len(retrieved_docs) > 0)
        self.assertTrue(len(retrieved_docs) <= 2)

        # Check properties of top result
        top_result = retrieved_docs[0]
        self.assertIn("score", top_result)
        self.assertIn("child_text", top_result)
        self.assertIn("text", top_result)

        # The top result should be the ChromaDB segment
        self.assertIn("ChromaDB", top_result["text"])


if __name__ == "__main__":
    unittest.main()
