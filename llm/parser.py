import json
import logging
from typing import Optional, Any

import httpx
from pydantic import BaseModel, ValidationError

from llm.client import AsyncOllamaClient
from llm.prompts import PromptFactory

logger = logging.getLogger("aria.llm.parser")

class StructuredOutputParser:
    """
    Handles Pydantic-based JSON extraction and validation.
    Implements an in-context self-correction loop when parsing fails.
    """
    def __init__(self, client: AsyncOllamaClient) -> None:
        self.client = client

    async def parse_and_validate(
        self,
        prompt: str,
        response_model: type[BaseModel],
        model: Optional[str] = None,
        max_attempts: int = 3
    ) -> BaseModel:
        """
        Generates instructions containing a JSON schema, requests completion,
        and runs a self-correction loop if structural validation fails.
        """
        schema_json = json.dumps(response_model.model_json_schema(), indent=2)
        system_instruction = (
            f"You are a structured data extractor. You must respond ONLY with a raw JSON object "
            f"conforming to the following JSON schema:\n{schema_json}\n"
            f"Do not include any explanation, markdown blocks, or extra text."
        )
        
        factory = PromptFactory()
        compiled_prompt = factory.compile_chat_prompt(
            system_prompt=system_instruction,
            user_prompt=prompt,
            model_family="llama3"
        )
        
        current_prompt = compiled_prompt
        
        for attempt in range(1, max_attempts + 1):
            logger.info(f"Attempt {attempt}/{max_attempts} to generate structured output.")
            raw_response = ""
            try:
                raw_response = await self.client.complete(
                    prompt=current_prompt,
                    model=model,
                    format="json"
                )
                parsed_object = response_model.model_validate_json(raw_response)
                logger.info(f"Successfully validated structured response on attempt {attempt}.")
                return parsed_object
                
            except (ValidationError, json.JSONDecodeError, httpx.HTTPError) as exc:
                logger.warning(f"Attempt {attempt} failed validation. Error: {exc}")
                if attempt == max_attempts:
                    logger.error("Max self-correction attempts reached.")
                    raise exc
                
                error_msg = str(exc)
                correction_feedback = (
                    f"{raw_response}<|eot_id|>"
                    f"<|start_header_id|>user<|end_header_id|>\n\n"
                    f"Your response was invalid and failed Pydantic validation.\n"
                    f"Validation Error: {error_msg}\n"
                    f"Please fix the response, ensuring all fields match the schema type constraints.<|eot_id|>"
                    f"<|start_header_id|>assistant<|end_header_id|>\n\n"
                )
                current_prompt = f"{current_prompt}{correction_feedback}"
        raise RuntimeError("Unexpected exit of self-correction loop.")
