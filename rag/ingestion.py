from abc import ABC, abstractmethod
import re
from typing import List, Dict, Any, Tuple
import uuid


class ChunkingStrategy(ABC):
    """Abstract base class for document chunking strategies."""

    @abstractmethod
    def split_document(self, text: str) -> List[str]:
        """Splits raw document text into chunks."""
        pass


class FixedSizeSlidingWindow(ChunkingStrategy):
    """
    Fixed-size window chunking with overlap.
    Splits text based on character bounds.
    """

    def __init__(self, window_size: int = 600, overlap: int = 150) -> None:
        self.window_size = window_size
        self.overlap = overlap

    def split_document(self, text: str) -> List[str]:
        if not text:
            return []
        chunks = []
        start = 0
        text_len = len(text)

        while start < text_len:
            end = min(start + self.window_size, text_len)
            chunks.append(text[start:end])
            if end == text_len:
                break
            start += self.window_size - self.overlap
        return chunks


class SemanticSentenceBoundary(ChunkingStrategy):
    """
    Semantic-boundary chunking.
    Splits document into sentences and groups them into chunks of a target size.
    """

    def __init__(self, max_chunk_size: int = 600) -> None:
        self.max_chunk_size = max_chunk_size

    def split_document(self, text: str) -> List[str]:
        if not text:
            return []
        # Basic robust sentence splitting using regex
        sentence_ends = re.compile(r"(?<!\w\.\w.)(?<![A-Z][a-z]\.)(?<=\.|\?)\s")
        sentences = sentence_ends.split(text)

        chunks = []
        current_chunk = []
        current_len = 0

        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            sent_len = len(sentence)
            if current_len + sent_len > self.max_chunk_size and current_chunk:
                chunks.append(" ".join(current_chunk))
                current_chunk = [sentence]
                current_len = sent_len
            else:
                current_chunk.append(sentence)
                current_len += sent_len + 1  # Add 1 for the space joining them

        if current_chunk:
            chunks.append(" ".join(current_chunk))

        return chunks


class ParentChildIndexer:
    """
    Manages parent-child chunk decomposition for hierarchical RAG.
    Creates small child chunks mapped to larger parent source paragraphs.
    """

    def __init__(
        self, parent_strategy: ChunkingStrategy, child_strategy: ChunkingStrategy
    ) -> None:
        self.parent_strategy = parent_strategy
        self.child_strategy = child_strategy

    def process_document(
        self, doc_text: str
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """
        Decomposes a document text into parents and children.
        Returns:
            Tuple of (parent_docs, child_docs)
            where each item is a dict with:
                - "id": unique uuid
                - "text": chunk text
                - "metadata": dict containing references (e.g. parent_id, child_ids)
        """
        parent_texts = self.parent_strategy.split_document(doc_text)
        parents = []
        children = []

        for parent_idx, parent_text in enumerate(parent_texts):
            parent_id = str(uuid.uuid4())
            parent_doc = {
                "id": parent_id,
                "text": parent_text,
                "metadata": {"type": "parent", "index": parent_idx, "child_ids": []},
            }

            # Decompose the parent text into smaller child text chunks
            child_texts = self.child_strategy.split_document(parent_text)
            child_ids = []

            for child_idx, child_text in enumerate(child_texts):
                child_id = str(uuid.uuid4())
                child_doc = {
                    "id": child_id,
                    "text": child_text,
                    "metadata": {
                        "type": "child",
                        "parent_id": parent_id,
                        "index": child_idx,
                    },
                }
                children.append(child_doc)
                child_ids.append(child_id)

            parent_doc["metadata"]["child_ids"] = child_ids
            parents.append(parent_doc)

        return parents, children
