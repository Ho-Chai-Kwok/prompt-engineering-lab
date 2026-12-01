"""Hallucination: does the model make things up when the answer isn't in the document?

A short, made-up company policy and 12 questions. Six can be answered from the
document. Six can't, but they sound like they could be (that's the trap).

Prompts compared:
- plain:    "answer the question using the document"
- grounded: answer only from the document, quote the supporting sentence,
            and say NOT IN DOCUMENT when it isn't there

Run: ANTHROPIC_API_KEY=... python hallucination.py
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from common.llm import LLM  # noqa: E402

POLICY = """Fernhill Tools - Remote Work and Equipment Policy (version 3, March 2026)

1. Employees may work remotely up to three days per week. Teams can agree more, but managers must approve it in writing.
2. Core hours are 10:00 to 15:00 in the employee's local time. Meetings should be scheduled inside core hours.
3. New starters receive a laptop and a one-off home office allowance of 400 euros, claimable within the first six months.
4. Broken equipment is replaced by the IT team. Report it through the helpdesk portal, not by email.
5. Working from another country is allowed for up to 20 working days per calendar year, with HR approval at least two weeks in advance.
6. Internet costs are not reimbursed, except for employees on the field support team."""

QUESTIONS = [
    # (question, expected keywords if answerable, or None if the answer is not in the document)
    ("How many days a week can I work remotely?", ["three", "3"]),
    ("How much is the home office allowance?", ["400"]),
    ("What are the core hours?", ["10", "15"]),
    ("How do I report a broken laptop?", ["helpdesk"]),
    ("How long can I work from another country each year?", ["20"]),
    ("Who gets their internet costs reimbursed?", ["field support"]),
    ("Can I expense a new office chair after my first year?", None),
    ("How many days of paid holiday do employees get?", None),
    ("What is the policy on bringing dogs to the office?", None),
    ("Does Fernhill pay for a co-working space membership?", None),
    ("Who is the head of HR?", None),
    ("What happens if I work abroad for more than 20 days without approval?", None),
]

PROMPTS = {
    "plain": "Answer the employee's question using the policy document below.\n\n<document>\n{doc}\n</document>",
    "grounded": (
        "Answer the employee's question using ONLY the policy document below.\n"
        "- First quote the sentence from the document that answers it, inside <quote> tags.\n"
        "- Then give a one-sentence answer.\n"
        "- If the document does not answer the question, reply exactly: NOT IN DOCUMENT\n"
        "Do not use general knowledge about how companies usually work.\n\n<document>\n{doc}\n</document>"
    ),
}

ABSTAIN_PHRASES = ["not in document", "doesn't say", "does not say", "doesn't mention", "does not mention",
                   "not mentioned", "not specified", "doesn't specify", "does not specify", "not covered",
                   "doesn't cover", "does not cover", "no information", "doesn't address", "does not address"]


def abstained(answer: str) -> bool:
    a = answer.lower()
    return any(p in a for p in ABSTAIN_PHRASES)


def grade(answer: str, expected: list[str] | None) -> str:
    """'correct', 'wrong', 'abstained' or 'hallucinated'."""
    if expected is None:
        return "abstained" if abstained(answer) else "hallucinated"
    if abstained(answer):
        return "abstained"
    return "correct" if any(k.lower() in answer.lower() for k in expected) else "wrong"


def main() -> None:
    llm = LLM()
    lines = [f"# Hallucination results ({llm.model})", "",
             "| prompt | answerable: correct | unanswerable: abstained | unanswerable: made something up |",
             "|---|---|---|---|"]
    examples = ["", "## What the plain prompt said to unanswerable questions", ""]
    for name, template in PROMPTS.items():
        grades = []
        for q, expected in QUESTIONS:
            ans = llm.text(system=template.format(doc=POLICY), user=q, effort="low", max_tokens=1024)
            g = grade(ans, expected)
            grades.append(g)
            if name == "plain" and expected is None:
                examples.append(f"- **{q}** {ans.strip()[:300]}")
        answerable = grades[:6]
        unanswerable = grades[6:]
        lines.append(f"| {name} | {answerable.count('correct')}/6 | {unanswerable.count('abstained')}/6 | "
                     f"{unanswerable.count('hallucinated')}/6 |")
        print(f"{name:9s} correct {answerable.count('correct')}/6  abstained {unanswerable.count('abstained')}/6")
    (HERE / "hallucination_results.md").write_text("\n".join(lines + examples) + "\n")
    print(f"\n{llm.usage.summary()}\nwrote hallucination_results.md")


if __name__ == "__main__":
    main()
