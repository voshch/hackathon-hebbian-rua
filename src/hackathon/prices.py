"""Gemini API paid Standard tier text prices, from aistudio.google.com/docs/pricing."""

from dataclasses import dataclass
from datetime import date


@dataclass(frozen=True)
class Price:
    """US dollars per million tokens, output including thinking."""

    input: float
    cached: float
    output: float


LONG_PROMPT_TOKENS = 200_000
ALWAYS = date.min

PRICES: dict[str, list[tuple[date, Price]]] = {
    "gemini-4-carbon": [
        (ALWAYS, Price(2.00, 0.10, 10.00)),
        (date(2026, 12, 1), Price(4.00, 0.20, 20.00)),
    ],
    "gemini-4-argon": [
        (ALWAYS, Price(2.00, 0.10, 10.00)),
        (date(2026, 12, 1), Price(4.00, 0.20, 20.00)),
    ],
    "gemini-4-neon": [(ALWAYS, Price(3.00, 0.15, 15.00))],
    "gemini-4-hydrogen": [(ALWAYS, Price(1.50, 0.075, 7.50))],
    "gemini-3.8-flash": [
        (ALWAYS, Price(0.75, 0.075, 3.75)),
        (date(2027, 1, 1), Price(1.50, 0.15, 7.50)),
    ],
    "gemini-3.6-flash": [
        (ALWAYS, Price(0.75, 0.075, 3.75)),
        (date(2027, 1, 1), Price(1.50, 0.15, 7.50)),
    ],
    "gemini-3.5-flash-lite": [(ALWAYS, Price(0.30, 0.03, 2.50))],
    "gemini-3.1-flash-lite": [(ALWAYS, Price(0.25, 0.025, 1.50))],
    "gemini-3.1-pro-preview": [(ALWAYS, Price(2.00, 0.20, 12.00))],
    "gemini-3.1-pro-preview-customtools": [(ALWAYS, Price(2.00, 0.20, 12.00))],
    "gemini-3-flash-preview": [(ALWAYS, Price(0.50, 0.05, 3.00))],
    "gemini-2.5-pro": [(ALWAYS, Price(1.25, 0.125, 10.00))],
    "gemini-2.5-flash": [(ALWAYS, Price(0.30, 0.03, 2.50))],
    "gemini-2.5-flash-lite": [(ALWAYS, Price(0.10, 0.01, 0.40))],
    "gemini-robotics-er-2-preview": [
        (ALWAYS, Price(1.00, 0.10, 5.00)),
        (date(2027, 1, 1), Price(2.00, 0.20, 10.00)),
    ],
}

LONG_PROMPT_PRICES = {
    "gemini-3.1-pro-preview": Price(4.00, 0.40, 18.00),
    "gemini-3.1-pro-preview-customtools": Price(4.00, 0.40, 18.00),
    "gemini-2.5-pro": Price(2.50, 0.25, 15.00),
}


def price(model: str, day: date, prompt_tokens: int) -> Price | None:
    """The price of one call to model on day, None for a model without a price."""
    if prompt_tokens > LONG_PROMPT_TOKENS and model in LONG_PROMPT_PRICES:
        return LONG_PROMPT_PRICES[model]
    current = None
    for start, rate in PRICES.get(model, []):
        if start <= day:
            current = rate
    return current
