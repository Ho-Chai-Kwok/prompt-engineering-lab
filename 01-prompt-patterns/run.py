"""Zero-shot vs few-shot vs chain-of-thought on a ticket classification task.

40 hand-written support tickets, 5 labels. Each strategy is a different prompt;
the model and the data stay the same. Results go to results.md.

Run: ANTHROPIC_API_KEY=... python run.py
     CLAUDE_MODEL=claude-haiku-5-5 python run.py   (much cheaper)
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from common.llm import LLM  # noqa: E402

LABELS = ["billing", "bug", "feature_request", "account", "other"]

BASE = (
    "You triage customer support tickets for a software company. "
    f"Classify each ticket into exactly one of these labels: {', '.join(LABELS)}.\n"
    "- billing: charges, invoices, refunds, plans and payment methods\n"
    "- bug: something in the product is broken or behaving wrongly\n"
    "- feature_request: asking for something the product does not do yet\n"
    "- account: login, security, profile and ownership of the account\n"
    "- other: anything that is not about using or paying for the product"
)

# few-shot examples are NOT in the test set, and the tricky ones are on purpose
FEW_SHOT = [
    ("I got a receipt but the amount is in euros, I pay in pounds.", "billing"),
    ("Clicking save wipes the whole form, lost an hour of work.", "bug"),
    ("Could we get an option to export to PDF?", "feature_request"),
    ("Please remove my old phone number from two-factor auth.", "account"),
    ("Is there a student discount?", "billing"),
    ("Do you have any job openings for designers?", "other"),
]

STRATEGIES = {
    "zero_shot": {
        "system": BASE + "\nReply with the label only.",
        "make_user": lambda t: f"Ticket: {t}",
    },
    "few_shot": {
        "system": BASE + "\nReply with the label only.\n\nExamples:\n"
        + "\n".join(f"Ticket: {t}\nLabel: {label}" for t, label in FEW_SHOT),
        "make_user": lambda t: f"Ticket: {t}",
    },
    "chain_of_thought": {
        "system": BASE
        + "\nFirst think it through inside <reasoning> tags: what is the customer actually asking for, "
        "and which label fits best if two seem possible. Then give the label inside <label> tags.",
        "make_user": lambda t: f"Ticket: {t}",
    },
}


def parse_label(text: str) -> str | None:
    tagged = re.search(r"<label>\s*(\w+)\s*</label>", text)
    candidate = (tagged.group(1) if tagged else text).strip().lower()
    for label in LABELS:
        if label in candidate:
            return label
    return None


def load_tickets(path: Path = HERE / "tickets.jsonl") -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def run_strategy(llm: LLM, name: str, tickets: list[dict]) -> dict:
    s = STRATEGIES[name]
    before_cost, before_calls, before_secs = llm.usage.cost, llm.usage.calls, llm.usage.seconds
    before_out = llm.usage.output_tokens
    correct, unparsed, mistakes = 0, 0, Counter()
    for t in tickets:
        reply = llm.text(system=s["system"], user=s["make_user"](t["text"]), effort="low", max_tokens=1024)
        pred = parse_label(reply)
        if pred is None:
            unparsed += 1
        elif pred == t["label"]:
            correct += 1
        else:
            mistakes[(t["label"], pred)] += 1
    calls = llm.usage.calls - before_calls
    return {
        "strategy": name,
        "accuracy": correct / len(tickets),
        "unparsed": unparsed,
        "avg_output_tokens": (llm.usage.output_tokens - before_out) / calls,
        "avg_latency_s": (llm.usage.seconds - before_secs) / calls,
        "cost": llm.usage.cost - before_cost,
        "mistakes": {f"{a} -> {b}": n for (a, b), n in mistakes.most_common()},
    }


def write_report(results: list[dict], model: str, path: Path = HERE / "results.md") -> None:
    lines = [f"# Results ({model})", "", "| strategy | accuracy | unparsed | avg output tokens | avg latency | cost |",
             "|---|---|---|---|---|---|"]
    for r in results:
        lines.append(f"| {r['strategy']} | {r['accuracy']:.3f} | {r['unparsed']} | {r['avg_output_tokens']:.0f} "
                     f"| {r['avg_latency_s']:.2f}s | ${r['cost']:.4f} |")
    lines += ["", "## Mistakes (true -> predicted)", ""]
    for r in results:
        lines.append(f"- {r['strategy']}: {r['mistakes'] or 'none'}")
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    llm = LLM()
    tickets = load_tickets()
    results = [run_strategy(llm, name, tickets) for name in STRATEGIES]
    for r in results:
        print(f"{r['strategy']:18s} acc {r['accuracy']:.3f}  out tokens {r['avg_output_tokens']:.0f}  ${r['cost']:.4f}")
    write_report(results, llm.model)
    print(f"\ntotal: {llm.usage.summary()}\nwrote results.md")


if __name__ == "__main__":
    main()
