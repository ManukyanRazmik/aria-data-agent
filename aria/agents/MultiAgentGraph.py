import logging
from typing import Any, Optional

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

from aria.agents.state import AgentState, VectorBackedMemoryManager
from aria.agents.supervisor import MultiAgentSupervisor

logger = logging.getLogger("aria.agents.MultiAgentGraph")


class MultiAgentGraph:
    """
    Constructs, compiles, and runs the multi-agent LangGraph topology.
    Handles long-term vector memory retrieval and saving.
    """

    def __init__(
        self,
        supervisor: Optional[MultiAgentSupervisor] = None,
        persist_dir: str = "./data/chroma",
    ) -> None:
        self.supervisor = supervisor or MultiAgentSupervisor()
        self.memory_manager = VectorBackedMemoryManager(persist_dir=persist_dir)
        self.graph = self._build_graph()

    def _build_graph(self) -> Any:
        """
        Creates and compiles the LangGraph StateGraph.
        """
        workflow = StateGraph(AgentState)

        # Add Nodes
        workflow.add_node("researcher", self.supervisor.researcher_node)
        workflow.add_node("writer", self.supervisor.writer_node)
        workflow.add_node("critic", self.supervisor.critic_node)
        workflow.add_node("fallback", self.supervisor.fallback_node)

        # Define standard edges
        workflow.add_edge(START, "researcher")
        workflow.add_edge("researcher", "writer")
        workflow.add_edge("writer", "critic")

        # Define conditional routing from Critic (Circuit Breaker routing)
        def route_critic(state: AgentState) -> str:
            if state.get("critic_approved", False):
                return "approved"
            elif state.get("loop_iteration", 0) >= 3:
                return "trip_breaker"
            else:
                return "re-evaluate"

        workflow.add_conditional_edges(
            "critic",
            route_critic,
            {"approved": END, "trip_breaker": "fallback", "re-evaluate": "researcher"},
        )

        # Transition Fallback node to END
        workflow.add_edge("fallback", END)

        # Use in-memory checkpoint saver
        checkpointer = MemorySaver()
        return workflow.compile(checkpointer=checkpointer)

    async def run(self, query: str, thread_id: str = "default") -> str:
        """
        Executes the multi-agent orchestration graph for a given user query.
        Retrieves long-term memory context beforehand and persists thread history afterwards.
        """
        logger.info(
            f"Running MultiAgentGraph for query: '{query}' (thread_id: '{thread_id}')"
        )

        # 1. Retrieve long-term conversation context
        long_term_context = ""
        try:
            long_term_context = self.memory_manager.retrieve_context(query)
        except Exception as exc:
            logger.warning(f"Failed to retrieve long-term context: {exc}")

        # 2. Setup initial state
        initial_state = {
            "user_query": query,
            "messages": [{"role": "user", "content": query}],
            "research_notes": "",
            "internal_draft": "",
            "critic_feedback": "",
            "loop_iteration": 0,
            "long_term_context": long_term_context,
            "final_report": "",
        }

        # 3. Invoke the compiled graph
        config = {"configurable": {"thread_id": thread_id}}
        final_state = await self.graph.ainvoke(initial_state, config=config)

        # 4. Resolve output report
        report = final_state.get("final_report")
        if not report:
            report = final_state.get("internal_draft", "No output generated.")

        # 5. Persist final interaction in long-term memory
        try:
            full_messages = list(final_state.get("messages", []))
            full_messages.append({"role": "assistant", "content": report})
            self.memory_manager.save_chat_history(thread_id, full_messages)
        except Exception as exc:
            logger.error(f"Failed to persist chat history to long-term memory: {exc}")

        return report
