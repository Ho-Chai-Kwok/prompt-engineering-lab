"""One small wrapper around the Anthropic SDK, shared by every project in this repo.

Why a wrapper: every experiment needs the same things (token usage, latency,
cost, refusal handling), and tests need to swap the real client for a fake one.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any

MODEL = os.getenv("CLAUDE_MODEL", "claude-opus-5-5")

# USD per million tokens, input / output. Check the pricing page, these change.
PRICES = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
}

# Models that support server-side refusal fallbacks. If a safety classifier
# declines a request, the API retries it on a fallback model in the same call.
FALLBACK_MODELS = {"claude-opus-5-5", "claude-sonnet-5-5"}


@dataclass
class Usage:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0
    by_model: dict[str, list[int]] = field(default_factory=dict)

    def add(self, model: str, inp: int, out: int, secs: float) -> None:
        self.calls += 1
        self.input_tokens += inp
        self.output_tokens += out
        self.seconds += secs
        tokens = self.by_model.setdefault(model, [0, 0])
        tokens[0] += inp
        tokens[1] += out

    @property
    def cost(self) -> float:
        total = 0.0
        for model, (inp, out) in self.by_model.items():
            p_in, p_out = PRICES.get(model, (0.0, 0.0))
            total += (inp * p_in + out * p_out) / 1e6
        return total

    def summary(self) -> str:
        return (f"{self.calls} calls, {self.input_tokens:,} in / {self.output_tokens:,} out tokens, "
                f"${self.cost:.4f}, {self.seconds / max(1, self.calls):.2f}s avg latency")


class RefusedError(RuntimeError):
    pass


class LLM:
    def __init__(self, client: Any = None, model: str = MODEL) -> None:
        if client is None:
            import anthropic

            client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from the environment
        self.client = client
        self.model = model
        self.usage = Usage()

    def create(self, **kwargs: Any):
        """Call the Messages API and record usage. Raises RefusedError on a refusal."""
        model = kwargs.pop("model", self.model)
        kwargs.setdefault("max_tokens", 4096)
        if model in FALLBACK_MODELS:
            kwargs.setdefault("betas", ["server-side-fallback-2026-07-01"])
            kwargs.setdefault("fallbacks", "default")
            api = self.client.beta.messages
        else:
            api = self.client.messages

        start = time.perf_counter()
        response = api.create(model=model, **kwargs)
        self.usage.add(model, response.usage.input_tokens, response.usage.output_tokens,
                       time.perf_counter() - start)
        if response.stop_reason == "refusal":
            raise RefusedError("the model declined this request")
        return response

    def text(self, system: str, user: str, effort: str = "low", **kwargs: Any) -> str:
        """Single-turn helper that returns just the text."""
        response = self.create(
            system=system,
            messages=[{"role": "user", "content": user}],
            output_config={"effort": effort, **kwargs.pop("output_config", {})},
            **kwargs,
        )
        return text_of(response)


def text_of(response) -> str:
    return "".join(b.text for b in response.content if b.type == "text")
