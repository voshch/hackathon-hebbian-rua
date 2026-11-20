"""Gemini client for structured answers, with retries and a running token and cost count."""

from google import genai
from google.genai import types
from pydantic import BaseModel

from hackathon.spinner import activity

TIMEOUT_MILLISECONDS = 120_000
ATTEMPTS = 3
RETRIED_STATUS_CODES = [408, 429, 500, 502, 503]
PRICES_PER_MILLION = {"gemini-4-carbon": (2.0, 10.0)}


class Gemini:
    def __init__(self, model: str) -> None:
        self.model = model
        self.calls = 0
        self.tokens = {"input": 0, "output": 0, "thinking": 0}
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
            self.tokens["input"] += usage.prompt_token_count or 0
            self.tokens["output"] += usage.candidates_token_count or 0
            self.tokens["thinking"] += usage.thoughts_token_count or 0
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
        """US dollars so far, thinking billed as output. None for a model without a price."""
        if self.model not in PRICES_PER_MILLION:
            return None
        input_price, output_price = PRICES_PER_MILLION[self.model]
        output = self.tokens["output"] + self.tokens["thinking"]
        return (self.tokens["input"] * input_price + output * output_price) / 1e6
