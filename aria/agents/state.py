import time
from typing import TypedDict, List, Dict
from aria.rag.vectorstore import LocalVectorStore


class AgentState(TypedDict):
    """
    State definition for the LangGraph multi-agent network.
    """

    user_query: str
    messages: List[Dict[str, str]]
    research_notes: str
    internal_draft: str
    critic_feedback: str
    loop_iteration: int
    long_term_context: str
    final_report: str


class ShortTermMemoryManager:
    """
    Manages a sliding message window to prevent LLM context window overflows.
    """

    def __init__(self, max_messages: int = 10) -> None:
        self.max_messages = max_messages

    def trim_messages(self, messages: List[Dict[str, str]]) -> List[Dict[str, str]]:
        """
        Trims the message history list to keep only the last max_messages.
        Ensures any system-level messages or the original query are preserved if possible,
        or just keeps a rolling sliding window of the last N turns.
        """
        if len(messages) <= self.max_messages:
            return messages

        # Keep the system message if there is one at index 0, and slide the rest
        system_msg = None
        start_idx = 0
        if messages and messages[0].get("role") == "system":
            system_msg = messages[0]
            start_idx = 1

        remaining_messages = messages[start_idx:]
        # Take the tail of the remaining messages
        tail_count = self.max_messages - (1 if system_msg else 0)
        trimmed_tail = remaining_messages[-tail_count:] if tail_count > 0 else []

        trimmed = []
        if system_msg:
            trimmed.append(system_msg)
        trimmed.extend(trimmed_tail)
        return trimmed


class VectorBackedMemoryManager:
    """
    Manages long-term conversational memory across threads/sessions using ChromaDB.
    """

    def __init__(
        self, persist_dir: str = "./data/chroma", collection_name: str = "aria_memory"
    ) -> None:
        self.vector_store = LocalVectorStore(
            persist_dir=persist_dir, collection_name=collection_name
        )

    def save_chat_history(
        self, thread_id: str, chat_history: List[Dict[str, str]]
    ) -> None:
        """
        Serializes and saves a chat thread's history as a semantic chunk in ChromaDB.
        """
        if not chat_history:
            return

        # Format history as structured text document
        history_lines = []
        for msg in chat_history:
            role = msg.get("role", "unknown").capitalize()
            content = msg.get("content", "")
            history_lines.append(f"{role}: {content}")

        serialized_text = "\n".join(history_lines)

        # Generate a unique document ID
        doc_id = f"thread_{thread_id}_{int(time.time())}"

        # Save directly to the vector store's underlying collection
        self.vector_store.collection.add(
            ids=[doc_id],
            documents=[serialized_text],
            metadatas=[
                {
                    "thread_id": thread_id,
                    "timestamp": time.time(),
                    "type": "chat_history",
                }
            ],
        )

    def retrieve_context(self, query: str, limit: int = 3) -> str:
        """
        Searches the long-term history for semantic matches to the query.
        Returns a formatted context string.
        """
        results = self.vector_store.collection.query(
            query_texts=[query], n_results=limit, where={"type": "chat_history"}
        )

        if not results or not results["documents"] or not results["documents"][0]:
            return ""

        documents = results["documents"][0]
        context_blocks = []
        for idx, doc in enumerate(documents):
            context_blocks.append(f"--- Past Conversation Excerpt {idx + 1} ---\n{doc}")

        return "\n\n".join(context_blocks)
