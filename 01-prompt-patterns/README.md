# Prompt patterns: zero-shot, few-shot, chain of thought

Level: beginner

The classic prompting techniques, tested properly instead of by vibes. Same model, same 40 support tickets, three different prompts. I measure accuracy, output tokens, latency and cost for each.

## The task

Sort a support ticket into `billing`, `bug`, `feature_request`, `account` or `other`. I wrote the 40 tickets in `tickets.jsonl` myself, 8 per label, and put a few awkward ones in on purpose (a cancelled plan that was still charged, a request to switch from Google login to a password, someone asking how to cite the product in a paper).

## The three prompts

- **zero-shot**: a system prompt that defines the five labels, then "reply with the label only".
- **few-shot**: the same, plus six worked examples. None of them appear in the test set, and two cover the tricky boundaries ("student discount" is billing, "job openings" is other).
- **chain of thought**: the same definitions, but the model reasons inside `<reasoning>` tags first and then answers inside `<label>` tags.

## Run it

```bash
pip install -r ../requirements.txt
export ANTHROPIC_API_KEY=...
python run.py                                   # uses claude-opus-5-5
CLAUDE_MODEL=claude-haiku-5-5 python run.py     # far cheaper
pytest                                          # offline, uses a fake client
```

The script writes `results.md` with accuracy, unparsed replies, average output tokens, latency, cost and a list of every mistake. 120 short calls in total.

## What I'm looking for

- Whether few-shot examples help most on the boundary cases, which is what I'd expect.
- How much explicit chain of thought costs in output tokens. Newer models already think before answering, so writing the reasoning out in the reply may not buy much accuracy on an easy task while costing more. I want the number, not the folklore.
- Whether the mistakes cluster. If every error is `account` vs `billing`, the fix is a better label definition, not a cleverer prompt.

## Design notes

- All calls go through `common/llm.py`, which records tokens, latency and cost for every call, and turns on server-side refusal fallbacks for the models that support them.
- Effort is set to `low` because this is a simple classification task. That alone keeps cost and latency down.
- The parser accepts a bare label or a `<label>` tag. Anything it can't parse counts as wrong, and is reported separately so a formatting problem doesn't hide inside the accuracy number.
