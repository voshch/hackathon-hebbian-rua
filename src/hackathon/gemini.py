"""Gemini client for structured answers, with retries and a running token and cost count."""

import logging
import time
from datetime import date

from google import genai
from google.genai import types
from pydantic import BaseModel

from hackathon.prices import price
from hackathon.settings import models_cache
from hackathon.spinner import activity

TIMEOUT_MILLISECONDS = 120_000
ATTEMPTS = 3
RETRIED_STATUS_CODES = [408, 429, 500, 502, 503]
MODELS_MAX_AGE_SECONDS = 86_400

logger = logging.getLogger(__name__)


def refresh_models() -> None:
    """Rewrite the model cache from the API when it is older than a day."""
    cache = models_cache()
    if cache.is_file() and time.time() - cache.stat().st_mtime < MODELS_MAX_AGE_SECONDS:
        return
    try:
        client = genai.Client()
        names = sorted(
            model.name.removeprefix("models/")
            for model in client.models.list()
            if model.name and "generateContent" in (model.supported_actions or [])
        )
    except Exception as error:
        logger.debug("could not list Gemini models: %s", error)
        return
    cache.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache.with_suffix(".tmp")
    temporary.write_text("".join(f"{name}\n" for name in names))
    temporary.replace(cache)


class Gemini:
    def __init__(self, model: str) -> None:
        self.model = model
        self.calls = 0
        self.tokens = {"input": 0, "output": 0, "thinking": 0}
        self.dollars = 0.0
        self._client = genai.Client(
            http_options=types.HttpOptions(
                timeout=TIMEOUT_MILLISECONDS,
                retry_options=types.HttpRetryOptions(
                    attempts=ATTEMPTS, http_status_codes=RETRIED_STATUS_CODES
                ),
            )
        ).aio

    async def generate(
        self, contents: object, config: types.GenerateContentConfig | None = None
    ) -> types.GenerateContentResponse:
        """One raw response, counted, for loops such as RUA's GeminiRobotTools."""
        with activity(f"waiting for {self.model}"):
            response = await self._client.models.generate_content(
                model=self.model, contents=contents, config=config
            )
        self.calls += 1
        usage = response.usage_metadata
        if usage is not None:
            prompt = usage.prompt_token_count or 0
            cached = usage.cached_content_token_count or 0
            output = usage.candidates_token_count or 0
            thinking = usage.thoughts_token_count or 0
            self.tokens["input"] += prompt
            self.tokens["output"] += output
            self.tokens["thinking"] += thinking
            rate = price(self.model, date.today(), prompt)
            if rate is not None:
                self.dollars += (
                    (prompt - cached) * rate.input
                    + cached * rate.cached
                    + (output + thinking) * rate.output
                ) / 1e6
        return response

    async def ask[T: BaseModel](self, contents: list[object], schema: type[T]) -> T:
        """One answer parsed into schema."""
        response = await self.generate(
            contents,
            types.GenerateContentConfig(
                response_mime_type="application/json", response_schema=schema
            ),
        )
        if not isinstance(response.parsed, schema):
            raise RuntimeError(f"Gemini returned no {schema.__name__}: {response.text}")
        return response.parsed

    def cost(self) -> float | None:
        """US dollars so far, None for a model without a price."""
        if price(self.model, date.today(), 0) is None:
            return None
        return self.dollars
