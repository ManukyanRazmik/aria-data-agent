import logging
from typing import Optional

import jinja2

logger = logging.getLogger("aria.llm.prompts")

# Define template strings for standard model formatting
LLAMA3_CHAT_TEMPLATE = (
    "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
    "{{ system_prompt }}<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n"
    "{{ user_prompt }}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
)

MISTRAL_CHAT_TEMPLATE = (
    "<s>[INST] {% if system_prompt %}{{ system_prompt }}\n\n{% endif %}"
    "{{ user_prompt }} [/INST]\n"
)

class PromptFactory:
    """
    Jinja2-based prompt compiler that handles formatting variations
    across different model families (e.g. Llama 3.1 and Mistral).
    """
    def __init__(self) -> None:
        self.templates = {
            "llama3": jinja2.Template(LLAMA3_CHAT_TEMPLATE),
            "mistral": jinja2.Template(MISTRAL_CHAT_TEMPLATE),
        }

    def compile_chat_prompt(
        self,
        system_prompt: str,
        user_prompt: str,
        model_family: str = "llama3"
    ) -> str:
        """
        Compiles system and user prompts into a single structured prompt string
        for the target model family.
        """
        template = self.templates.get(model_family.lower())
        if not template:
            logger.warning(f"Unknown model family '{model_family}'. Using default fallback formatting.")
            return f"System: {system_prompt}\nUser: {user_prompt}\nAssistant:"

        return template.render(
            system_prompt=system_prompt,
            user_prompt=user_prompt
        )
