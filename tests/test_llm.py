import unittest
import logging
from pydantic import BaseModel, Field

# Import library components
from aria.config import settings
from aria.llm.client import AsyncOllamaClient
from aria.llm.prompts import PromptFactory
from aria.llm.parser import StructuredOutputParser

# Suppress external library verbose logging
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)


class UserProfile(BaseModel):
    """Test model for structured output validation."""

    name: str = Field(description="The full name of the person.")
    age: int = Field(description="The age in years.")
    skills: list[str] = Field(description="List of professional skills.")


class TestLLMFoundations(unittest.IsolatedAsyncioTestCase):

    def setUp(self):
        self.logger = logging.getLogger("aria.test_llm")
        self.logger.setLevel(logging.INFO)

    def test_prompt_factory(self):
        """Test Prompt Factory compiles chat templates correctly."""
        factory = PromptFactory()
        system_prompt = "You are a database engineer."
        user_prompt = "Design a schema for user metadata."

        compiled_llama3 = factory.compile_chat_prompt(
            system_prompt, user_prompt, model_family="llama3"
        )
        compiled_mistral = factory.compile_chat_prompt(
            system_prompt, user_prompt, model_family="mistral"
        )

        self.assertIn("<|begin_of_text|>", compiled_llama3)
        self.assertIn("<|start_header_id|>system<|end_header_id|>", compiled_llama3)
        self.assertIn("<s>[INST]", compiled_mistral)
        self.assertIn("[/INST]", compiled_mistral)

    async def test_correction_loop(self):
        """Test Structured Output Parser self-correction behavior."""
        client = AsyncOllamaClient()
        parser = StructuredOutputParser(client)

        original_complete = client.complete
        call_count = 0

        async def mock_complete(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return '{"name": "Alice", "age": "thirty"}'  # Missing skills and invalid age type
            else:
                return '{"name": "Alice", "age": 30, "skills": ["python", "ai"]}'

        client.complete = mock_complete
        try:
            result = await parser.parse_and_validate(
                prompt="Extract profile info for Alice.", response_model=UserProfile
            )
            self.assertEqual(result.name, "Alice")
            self.assertEqual(result.age, 30)
            self.assertIn("python", result.skills)
            self.assertEqual(call_count, 2)
        finally:
            client.complete = original_complete

    async def test_live_ollama_generation(self):
        """Test Live LLM text generation against active Ollama server."""
        client = AsyncOllamaClient()
        try:
            response = await client.complete(
                prompt="Explain what an AI agent is in 10 words.",
                model=settings.primary_model,
            )
            self.assertTrue(len(response.strip()) > 0)
        except Exception as exc:
            self.skipTest(f"Live Ollama server is offline or model is missing: {exc}")


if __name__ == "__main__":
    unittest.main()
