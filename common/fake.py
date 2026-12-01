"""A fake Anthropic client for tests. It returns scripted responses and records requests."""
from __future__ import annotations

from types import SimpleNamespace
from typing import Callable


def text_block(text: str):
    return SimpleNamespace(type="text", text=text)


def tool_block(name: str, input: dict, id: str = "toolu_1"):
    return SimpleNamespace(type="tool_use", name=name, input=input, id=id)


def response(*blocks, stop_reason: str = "end_turn", inp: int = 100, out: int = 20):
    return SimpleNamespace(content=list(blocks), stop_reason=stop_reason,
                           usage=SimpleNamespace(input_tokens=inp, output_tokens=out))


class FakeClient:
    """Pass either a list of responses (returned in order) or a function of the request kwargs."""

    def __init__(self, replies: list | Callable) -> None:
        self.replies = replies
        self.requests: list[dict] = []
        endpoint = SimpleNamespace(create=self._create)
        self.messages = endpoint
        self.beta = SimpleNamespace(messages=endpoint)

    def _create(self, **kwargs):
        # copy the message list: the caller keeps appending to the same list object
        self.requests.append({**kwargs, "messages": list(kwargs.get("messages", []))})
        if callable(self.replies):
            return self.replies(kwargs)
        return self.replies.pop(0)
