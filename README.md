# Prompt engineering lab

Three projects on prompting with the Claude API, each built as a small experiment with a dataset, a measurement and a written conclusion. They get harder as they go.

| # | project | level | what it covers |
|---|---|---|---|
| 01 | [Prompt patterns](01-prompt-patterns) | beginner | system prompts, zero-shot, few-shot, chain of thought, measuring accuracy and cost |
| 02 | [Structured extraction](02-structured-extraction) | intermediate | JSON output, Pydantic validation with retries, JSON schema outputs, strict tool calling |
| 03 | [Failure modes](03-failure-modes) | intermediate to advanced | prompt injection attacks and layered defences, hallucination and grounding |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export ANTHROPIC_API_KEY=...
```

Every script defaults to `claude-opus-5-5`. Set `CLAUDE_MODEL=claude-haiku-5-5` for much cheaper runs. All calls go through [`common/llm.py`](common/llm.py), which tracks tokens, latency and cost, and handles refusals.

The tests use a fake client from [`common/fake.py`](common/fake.py), so `pytest` runs offline in under a second and costs nothing.

## The short version of what I learned

1. A prompt change is a code change. It needs a dataset and a number before and after, not a feeling.
2. Schemas guarantee valid JSON, not correct JSON.
3. Prompts make injection less likely. Code makes it impossible for the damage to happen. Use both.

Part of my [AI engineering roadmap](https://github.com/Ho-Chai-Kwok/ai-engineering-roadmap).
