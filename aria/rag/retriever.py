import asyncio
from typing import List, Dict, Any
import re
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder
import torch

from aria.rag.vectorstore import LocalVectorStore


class HybridRetriever:
    """
    Implements a hybrid retrieval pipeline using:
    1. Lexical retrieval via rank_bm25.
    2. Semantic retrieval via ChromaDB.
    3. Reciprocal Rank Fusion (RRF) to merge rankings.
    4. Cross-Encoder reranking offloaded to a background thread.
    """

    def __init__(
        self,
        vector_store: LocalVectorStore,
        reranker_model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        k_rrf: int = 60,
    ) -> None:
        self.vector_store = vector_store
        self.k_rrf = k_rrf
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        # Load local cross-encoder model for reranking
        self.reranker = CrossEncoder(reranker_model_name, device=self.device)

        # In-memory BM25 index variables
        self.bm25 = None
        self.corpus_ids = []
        self.corpus_documents = []
        self.corpus_metadatas = []

        # Build the BM25 index initially
        self.rebuild_bm25_index()

    def _tokenize(self, text: str) -> List[str]:
        """Simple tokenizer to split text into words, removing punctuation."""
        return re.findall(r"\b\w+\b", text.lower())

    def rebuild_bm25_index(self) -> None:
        """Loads all documents from ChromaDB and builds the BM25 index in memory."""
        all_docs = self.vector_store.collection.get()
        if not all_docs or not all_docs["ids"]:
            self.bm25 = None
            self.corpus_ids = []
            self.corpus_documents = []
            self.corpus_metadatas = []
            return

        self.corpus_ids = all_docs["ids"]
        self.corpus_documents = all_docs["documents"]
        self.corpus_metadatas = all_docs["metadatas"]

        tokenized_corpus = [self._tokenize(doc) for doc in self.corpus_documents]
        self.bm25 = BM25Okapi(tokenized_corpus)

    def _query_bm25(self, query: str, top_k: int = 20) -> List[Dict[str, Any]]:
        """Queries the in-memory BM25 index."""
        if not self.bm25:
            return []

        tokenized_query = self._tokenize(query)
        scores = self.bm25.get_scores(tokenized_query)

        # Sort documents by score in descending order
        doc_indices_scores = sorted(
            enumerate(scores), key=lambda x: x[1], reverse=True
        )[:top_k]

        results = []
        for rank, (idx, score) in enumerate(doc_indices_scores, start=1):
            metadata = self.corpus_metadatas[idx] or {}
            results.append(
                {
                    "child_id": self.corpus_ids[idx],
                    "child_text": self.corpus_documents[idx],
                    "parent_id": metadata.get("parent_id", ""),
                    "parent_text": metadata.get("parent_text", ""),
                    "score": float(score),
                    "rank": rank,
                }
            )
        return results

    def _apply_rrf(
        self, bm25_results: List[Dict[str, Any]], semantic_results: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Combines two ranked result lists using Reciprocal Rank Fusion (RRF).
        """
        rrf_scores = {}
        doc_mapping = {}

        # Helper to process a results list and track rankings
        def process_results(results):
            for rank_idx, doc in enumerate(results):
                child_id = doc["child_id"]
                # Save the document metadata mapping
                if child_id not in doc_mapping:
                    doc_mapping[child_id] = doc

                # RRF score = sum( 1 / (k + rank) )
                rank = rank_idx + 1  # 1-indexed
                rrf_scores[child_id] = rrf_scores.get(child_id, 0.0) + (
                    1.0 / (self.k_rrf + rank)
                )

        process_results(bm25_results)
        process_results(semantic_results)

        # Sort docs by RRF score in descending order
        sorted_ids = sorted(
            rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True
        )

        fused_results = []
        for child_id in sorted_ids:
            doc = doc_mapping[child_id]
            doc["rrf_score"] = rrf_scores[child_id]
            fused_results.append(doc)

        return fused_results

    async def retrieve(self, query: str, top_k: int = 4) -> List[Dict[str, Any]]:
        """
        Retrieves relevant documents using a two-stage hybrid pipeline:
        Stage 1: Concurrent BM25 + Vector query, merged via RRF (Top 20 candidates).
        Stage 2: Cross-Encoder reranking (offloaded to thread pool), keeping Top top_k.
        """
        # Fetch semantic candidates from ChromaDB
        semantic_results = self.vector_store.query_semantic(query, top_k=20)

        # Fetch lexical candidates from BM25
        bm25_results = self._query_bm25(query, top_k=20)

        # Merge results using RRF
        candidates = self._apply_rrf(bm25_results, semantic_results)[:20]
        if not candidates:
            return []

        # Extract texts for the cross-encoder reranker
        candidate_texts = [c["child_text"] for c in candidates]
        pairs = [[query, text] for text in candidate_texts]

        # Concurrency Guardrail: Offload CPU/GPU prediction to background thread
        rerank_scores = await asyncio.to_thread(self.reranker.predict, pairs)

        # Assign rerank scores to candidates
        for idx, score in enumerate(rerank_scores):
            candidates[idx]["rerank_score"] = float(score)

        # Sort candidates by rerank score in descending order
        reranked_candidates = sorted(
            candidates, key=lambda x: x["rerank_score"], reverse=True
        )

        # Deduplicate candidates by parent_id to prevent redundant context
        seen_parents = set()
        deduplicated = []

        for cand in reranked_candidates:
            parent_id = cand["parent_id"]
            if parent_id not in seen_parents:
                seen_parents.add(parent_id)
                deduplicated.append(
                    {
                        "text": cand[
                            "parent_text"
                        ],  # Return the full parent text to LLM
                        "child_text": cand["child_text"],
                        "score": cand["rerank_score"],
                    }
                )
            if len(deduplicated) >= top_k:
                break

        return deduplicated
