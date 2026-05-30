import unittest
from unittest.mock import patch
import logging

from aria.agents.state import ShortTermMemoryManager, VectorBackedMemoryManager
from aria.agents.supervisor import MultiAgentSupervisor
from aria.agents.MultiAgentGraph import MultiAgentGraph
from aria.llm.client import AsyncOllamaClient

# Suppress external library verbose logging
logging.getLogger("chromadb").setLevel(logging.WARNING)
logging.getLogger("sentence_transformers").setLevel(logging.WARNING)


class TestStatefulAgents(unittest.IsolatedAsyncioTestCase):

    def setUp(self) -> None:
        self.memory_manager = ShortTermMemoryManager(max_messages=6)

        # Initialize a test long-term memory manager with a test collection
        self.long_term_manager = VectorBackedMemoryManager(
            persist_dir="./data/chroma", collection_name="aria_test_memory_unittest"
        )
        self.long_term_manager.vector_store.reset_collection()

    def test_sliding_short_term_memory(self):
        """Checks that ShortTermMemoryManager correctly slides and trims history."""
        # 1. Without system message
        messages = [{"role": "user", "content": f"msg {i}"} for i in range(10)]
        trimmed = self.memory_manager.trim_messages(messages)
        self.assertEqual(len(trimmed), 6)
        self.assertEqual(trimmed[0]["content"], "msg 4")
        self.assertEqual(trimmed[-1]["content"], "msg 9")

        # 2. With system message at index 0 (should be preserved)
        messages_with_sys = [{"role": "system", "content": "You are ARIA"}] + [
            {"role": "user", "content": f"msg {i}"} for i in range(10)
        ]
        trimmed_sys = self.memory_manager.trim_messages(messages_with_sys)
        self.assertEqual(len(trimmed_sys), 6)
        self.assertEqual(trimmed_sys[0]["role"], "system")
        self.assertEqual(trimmed_sys[0]["content"], "You are ARIA")
        self.assertEqual(trimmed_sys[1]["content"], "msg 5")
        self.assertEqual(trimmed_sys[-1]["content"], "msg 9")

    async def test_long_term_memory_lifecycle(self):
        """Verifies saving chat histories and semantic retrieval."""
        test_history = [
            {"role": "user", "content": "Tell me about quantum computing basics."},
            {
                "role": "assistant",
                "content": "Quantum computing uses qubits instead of bits.",
            },
        ]

        self.long_term_manager.save_chat_history("thread_123", test_history)

        # Verify persistence and retrieval
        context = self.long_term_manager.retrieve_context("quantum computing", limit=1)
        self.assertIn("qubits", context)
        self.assertIn("Quantum computing", context)

        # Retrieve with irrelevant query should still work (matches similarity ranking)
        context_other = self.long_term_manager.retrieve_context("recipes", limit=1)
        self.assertTrue(len(context_other) > 0)

    @patch("aria.llm.client.AsyncOllamaClient.complete")
    async def test_agent_graph_standard_flow(self, mock_complete):
        """Test that the agent graph executes successfully when Critic approves immediately."""
        # Setup mock responses for Writer and Critic
        # Writer:
        # Critic: approved = True
        mock_complete.side_effect = [
            "Mocked Writer Draft: ARIA is an AI framework.",  # Writer node
            '{"approved": true, "feedback": ""}',  # Critic node (Pydantic check)
        ]

        mock_client = AsyncOllamaClient()
        supervisor = MultiAgentSupervisor(client=mock_client)
        agent_graph = MultiAgentGraph(
            supervisor=supervisor, persist_dir="./data/chroma"
        )

        # Reset test RAG collection to prevent index mismatch
        supervisor.vector_store.reset_collection()

        report = await agent_graph.run("Who is ARIA?", thread_id="test_thread_std")

        self.assertIn("Mocked Writer Draft", report)
        self.assertNotIn("LOW CONFIDENCE WARNING", report)
        # Ensure complete was called twice (once for writer, once for critic)
        self.assertEqual(mock_complete.call_count, 2)

    @patch("aria.llm.client.AsyncOllamaClient.complete")
    async def test_agent_graph_circuit_breaker(self, mock_complete):
        """Test that graph loops and fallback node is triggered when Critic rejects continuously."""
        # Setup mock responses:
        # Loop 1: Writer draft, Critic rejection
        # Loop 2: Writer draft, Critic rejection
        # Loop 3: Writer draft, Critic rejection
        # Loop 4: Circuit breaker triggers before writing, routes directly to Fallback
        mock_complete.side_effect = [
            "Draft 1",
            '{"approved": false, "feedback": "Fix 1"}',
            "Draft 2",
            '{"approved": false, "feedback": "Fix 2"}',
            "Draft 3",
            '{"approved": false, "feedback": "Fix 3"}',
        ]

        mock_client = AsyncOllamaClient()
        supervisor = MultiAgentSupervisor(client=mock_client)
        agent_graph = MultiAgentGraph(
            supervisor=supervisor, persist_dir="./data/chroma"
        )

        # Reset test collections
        supervisor.vector_store.reset_collection()

        report = await agent_graph.run(
            "Write a complex report.", thread_id="test_thread_cb"
        )

        self.assertIn("LOW CONFIDENCE WARNING", report)
        self.assertIn("Fix 3", report)
        self.assertIn("Draft 3", report)

        # Complete should be called 6 times (3 for Writer, 3 for Critic)
        self.assertEqual(mock_complete.call_count, 6)


if __name__ == "__main__":
    unittest.main()
