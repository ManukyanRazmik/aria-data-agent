import asyncio
import logging
import time
from typing import AsyncIterator, Dict, Any, Optional

import httpx
from aria.config import settings

logger = logging.getLogger("aria.llm.client")


class AsyncOllamaClient:
    """
    Asynchronous client wrapper for local Ollama service.
    Provides resilient connections with timeout management, exponential backoff retries,
    and latency profiling (TTFT and total processing time).
    """

    def __init__(
        self, base_url: Optional[str] = None, timeout: Optional[float] = None
    ) -> None:
        self.base_url = base_url or settings.ollama_base_url
        self.timeout = timeout or settings.default_timeout

    async def _post_with_retry(
        self, client: httpx.AsyncClient, endpoint: str, payload: Dict[str, Any]
    ) -> httpx.Response:
        max_attempts = 3
        url = f"{self.base_url}{endpoint}"
        for attempt in range(max_attempts):
            try:
                response = await client.post(url, json=payload, timeout=self.timeout)
                response.raise_for_status()
                return response
            except (httpx.HTTPError, httpx.TimeoutException) as exc:
                wait_time = 2**attempt
                logger.warning(
                    f"Ollama API request failed on attempt {attempt + 1}/{max_attempts}. "
                    f"Error: {exc}. Retrying in {wait_time}s..."
                )
                if attempt == max_attempts - 1:
                    logger.error("Maximum retry attempts reached. Raising exception.")
                    raise exc
                await asyncio.sleep(wait_time)
        raise RuntimeError("Unexpected end of retry loop.")

    async def complete(
        self,
        prompt: str,
        model: Optional[str] = None,
        num_ctx: Optional[int] = None,
        format: Optional[Any] = None,
    ) -> str:
        target_model = model or settings.primary_model
        target_num_ctx = num_ctx or settings.default_num_ctx
        payload = {
            "model": target_model,
            "prompt": prompt,
            "stream": False,
            "options": {"num_ctx": target_num_ctx},
        }
        if format:
            payload["format"] = format
        start_time = time.perf_counter()
        async with httpx.AsyncClient() as client:
            try:
                response = await self._post_with_retry(client, "/api/generate", payload)
                latency = time.perf_counter() - start_time
                result: Dict[str, Any] = response.json()
                generation_text = result.get("response", "")
                logger.info(
                    f"Complete generation for model '{target_model}' succeeded. Latency: {latency:.4f}s."
                )
                return generation_text
            except Exception as exc:
                logger.error(f"Complete generation failed: {exc}")
                raise exc

    async def stream(
        self,
        prompt: str,
        model: Optional[str] = None,
        num_ctx: Optional[int] = None,
        format: Optional[Any] = None,
    ) -> AsyncIterator[str]:
        target_model = model or settings.primary_model
        target_num_ctx = num_ctx or settings.default_num_ctx
        payload = {
            "model": target_model,
            "prompt": prompt,
            "stream": True,
            "options": {"num_ctx": target_num_ctx},
        }
        if format:
            payload["format"] = format
        start_time = time.perf_counter()
        ttft_logged = False
        async with httpx.AsyncClient() as client:
            async with client.stream(
                "POST",
                f"{self.base_url}/api/generate",
                json=payload,
                timeout=self.timeout,
            ) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line:
                        continue
                    try:
                        import json

                        chunk_data = json.loads(line)
                        if not ttft_logged:
                            ttft = time.perf_counter() - start_time
                            logger.info(f"Ollama stream started. TTFT: {ttft:.4f}s.")
                            ttft_logged = True
                        text = chunk_data.get("response", "")
                        yield text
                        if chunk_data.get("done", False):
                            break
                    except Exception as exc:
                        logger.error(f"Error parsing stream chunk: {exc}")
                        raise exc
        total_latency = time.perf_counter() - start_time
        logger.info(f"Ollama stream completed. Total Latency: {total_latency:.4f}s.")
