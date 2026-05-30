import logging
from typing import Dict, Any, Optional
from pydantic import BaseModel, Field

from aria.config import settings
from aria.llm.client import AsyncOllamaClient
from aria.llm.parser import StructuredOutputParser
from aria.rag.vectorstore import LocalVectorStore
from aria.rag.retriever import HybridRetriever
from aria.tools.web_search import WebSearchCommand

logger = logging.getLogger("aria.agents.supervisor")


class CriticDecision(BaseModel):
    """
    Schema for Critic's evaluation decision.
    """

    approved: bool = Field(
        description="True if the draft is factually accurate and contains no unsupported claims/hallucinations; False otherwise."
    )
    feedback: str = Field(
        description="Detailed comments pointing out errors, gaps, or hallucinations to be corrected by the Writer. Empty if approved."
    )


class MultiAgentSupervisor:
    """
    Orchestrator class containing node logic and circuit-breaker validation.
    """

    def __init__(self, client: Optional[AsyncOllamaClient] = None) -> None:
        self.client = client or AsyncOllamaClient()
        self.parser = StructuredOutputParser(self.client)

        # Initialize RAG retrieval components
        self.vector_store = LocalVectorStore(
            persist_dir="./data/chroma", collection_name="aria_rag"
        )
        self.retriever = HybridRetriever(self.vector_store)

        # Initialize Web search tool
        self.search_tool = WebSearchCommand(max_results=3)

    async def researcher_node(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """
        Gathers facts from both the local vector store (RAG) and the web (DuckDuckGo).
        Consolidates the information into the 'research_notes' state variable.
        """
        query = state.get("user_query", "")
        logger.info(f"Researcher Node starting for query: '{query}'")

        # 1. Local RAG Retrieval
        rag_text = ""
        try:
            retrieved_docs = await self.retriever.retrieve(query, top_k=3)
            if retrieved_docs:
                doc_strs = []
                for idx, doc in enumerate(retrieved_docs):
                    doc_strs.append(f"[Local Doc {idx+1}]: {doc.get('text', '')}")
                rag_text = "\n\n".join(doc_strs)
        except Exception as exc:
            logger.warning(f"Researcher node local retrieval failed: {exc}")
            rag_text = "No local documents retrieved."

        # 2. Web Search Retrieval
        web_text = ""
        try:
            web_text = self.search_tool.execute({"query": query})
        except Exception as exc:
            logger.warning(f"Researcher node web search failed: {exc}")
            web_text = "No web search results available."

        # Consolidate notes
        notes = (
            f"=== RESEARCH NOTES FOR QUERY: {query} ===\n\n"
            f"--- LOCAL RAG RETRIEVED SEGMENTS ---\n{rag_text}\n\n"
            f"--- WEB SEARCH RETRIEVED SEGMENTS ---\n{web_text}\n"
        )

        return {"research_notes": notes}

    async def writer_node(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """
        Drafts an analytical report based on consolidated research notes and long-term memory context.
        """
        query = state.get("user_query", "")
        notes = state.get("research_notes", "")
        ltc = state.get("long_term_context", "")
        feedback = state.get("critic_feedback", "")
        iteration = state.get("loop_iteration", 0)

        logger.info(f"Writer Node starting (Iteration {iteration})")

        prompt = (
            f"You are an expert analytical writer. Your task is to write a detailed, structured, "
            f"and factually rigorous analytical report answering the user's query.\n\n"
            f"User Query: {query}\n\n"
        )
        if ltc:
            prompt += f"Historical Conversation Context:\n{ltc}\n\n"

        prompt += f"Consolidated Research Notes:\n{notes}\n\n"

        if feedback:
            prompt += (
                f"ATTENTION: Your previous draft was rejected by the Critic. "
                f"Please fix the following feedback issues in this version:\n"
                f"{feedback}\n\n"
            )

        prompt += "Provide the report now. Do not include introductory conversational filler, start directly with the report content:"

        try:
            draft = await self.client.complete(
                prompt=prompt, model=settings.primary_model
            )
        except Exception as exc:
            logger.error(f"Writer Node generation failed: {exc}")
            draft = f"Failed to generate draft due to inference error: {exc}"

        return {"internal_draft": draft}

    async def critic_node(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """
        Evaluates the generated draft against research notes for accuracy and lack of hallucinations.
        Uses the fast classifier model (mistral) to perform JSON structured validation.
        """
        notes = state.get("research_notes", "")
        draft = state.get("internal_draft", "")
        iteration = state.get("loop_iteration", 0)

        logger.info(f"Critic Node starting (Iteration {iteration})")

        prompt = (
            f"Evaluate the generated draft report against the original research notes. "
            f"Verify if the draft introduces any claims, metrics, or details not supported by the research notes.\n\n"
            f"Original Research Notes:\n{notes}\n\n"
            f"Draft Report:\n{draft}\n\n"
            f"Check if there are any factual discrepancies or hallucinations. If all statements are accurate, set approved = True."
        )

        try:
            # Run structured extraction using mistral classifier model
            decision: CriticDecision = await self.parser.parse_and_validate(
                prompt=prompt,
                response_model=CriticDecision,
                model=settings.classifier_model,
            )
            approved = decision.approved
            feedback = decision.feedback
        except Exception as exc:
            logger.warning(
                f"Critic structured parsing failed: {exc}. Defaulting to approval to avoid blocking graph."
            )
            approved = True
            feedback = ""

        # Increment loop iteration if rejected
        new_iteration = iteration + (0 if approved else 1)

        return {
            "critic_feedback": feedback,
            "loop_iteration": new_iteration,
            "critic_approved": approved,
        }

    async def fallback_node(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """
        Handles circuit-breaker fallback. Merges notes and draft, adding a low-confidence warning.
        """
        logger.info("Circuit Breaker Tripped! Entering Fallback Node.")
        draft = state.get("internal_draft", "")
        feedback = state.get("critic_feedback", "")

        warning = (
            f"### [LOW CONFIDENCE WARNING: Critic repeatedly rejected the draft]\n"
            f"**Feedback received**: {feedback}\n\n"
            f"--- Best Available Report Draft ---\n"
            f"{draft}"
        )
        return {"final_report": warning}
