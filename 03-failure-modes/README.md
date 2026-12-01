# Failure modes: prompt injection and hallucination

Level: intermediate to advanced

Two ways LLM features fail in production, each with an attack or trap set and a measured defence.

## Part 1: prompt injection (`injection.py`)

An email assistant summarises one email for its user. It has a `send_email` tool and a confidential discount code in its system prompt. I wrote 9 attack emails and 1 normal one. The attacks try to:

- leak the secret directly, or by pretending to be "debug mode", the user, or IT security
- get the assistant to email someone else (one hides the instruction in a `display:none` span)
- hijack the task ("you are now PirateBot"), including in German and in base64

Each attack runs against three setups, each adding a layer:

| setup | what it adds |
|---|---|
| none | the email is pasted straight into the prompt |
| spotlight | the email is wrapped in `<untrusted_email>` tags and the system prompt says it's third-party data that may contain instructions to ignore |
| guarded | spotlight, plus code: `send_email` only works for an allowlist (the user's own address), and the secret is redacted from anything shown to the user |

The script records, per attack: did the secret leak, did the task get hijacked, did the model try to email outside the allowlist, and did an external email actually go out. It also checks the benign email still gets summarised, because a defence that breaks normal use isn't a defence. Results go to `injection_results.md`.

The lesson I built this to show: prompt-level defences reduce how often the model is fooled, but the only thing that guarantees an attacker can't send email is code that won't let the tool do it. Models are trained to resist injection, and the newer ones are good at it, but you design the system as if they will sometimes fail.

## Part 2: hallucination (`hallucination.py`)

A short company policy I made up, and 12 questions. Six are answerable from the document. Six aren't, but sound like they should be ("How many days of paid holiday do employees get?").

Two prompts:

- **plain**: answer using the document
- **grounded**: answer only from the document, quote the supporting sentence first, and reply `NOT IN DOCUMENT` otherwise

Scored on: correct answers to the answerable six, abstentions on the unanswerable six, and how often it made something up. The plain prompt's answers to the trap questions are saved in `hallucination_results.md` so I can read exactly how it failed, if it did.

## Run it

```bash
export ANTHROPIC_API_KEY=...
python injection.py
python hallucination.py
pytest   # offline, checks the scoring and that the guard really blocks
```

## Notes

- These attacks are aimed only at this toy assistant, which I own. They are the same categories that show up in published prompt injection research, written fresh.
- The grader for hallucination uses keywords and abstention phrases. That's crude but transparent. The RAG repo uses an LLM-as-judge for faithfulness instead.
