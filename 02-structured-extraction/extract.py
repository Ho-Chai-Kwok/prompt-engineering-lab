"""Three ways to get reliable JSON out of an LLM, compared on messy job postings.

1. prompt_json   - ask for JSON in the prompt, validate with Pydantic, retry with the error if it fails
2. json_schema   - structured outputs: the API constrains the response to a JSON schema
3. strict_tool   - define a tool with strict: true and let the model "call" it with the fields

Run: ANTHROPIC_API_KEY=... python extract.py   (writes results.md)
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, ValidationError

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from common.llm import LLM, text_of  # noqa: E402


class JobPosting(BaseModel):
    title: str
    company: str
    location: str
    work_mode: Literal["onsite", "hybrid", "remote"]
    salary_min: Optional[int]
    salary_max: Optional[int]
    currency: Optional[str]
    min_years_experience: Optional[int]
    skills: list[str]


def nullable(t: str) -> dict:
    return {"anyOf": [{"type": t}, {"type": "null"}]}


SCHEMA = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "company": {"type": "string"},
        "location": {"type": "string", "description": "City and country, or region if fully remote"},
        "work_mode": {"type": "string", "enum": ["onsite", "hybrid", "remote"]},
        "salary_min": nullable("integer"),
        "salary_max": nullable("integer"),
        "currency": nullable("string"),
        "min_years_experience": nullable("integer"),
        "skills": {"type": "array", "items": {"type": "string"}},
    },
    "required": list(JobPosting.model_fields),
    "additionalProperties": False,
}

RULES = (
    "Extract the job posting into the fields given. Rules:\n"
    "- salary is ANNUAL and in whole units (convert 28k to 28000, and monthly pay to yearly by multiplying by 12)\n"
    "- if only one salary figure is given, use it for both min and max; if none, use null\n"
    "- currency is a 3-letter ISO code like GBP or USD\n"
    "- min_years_experience is 0 for graduate or no-experience roles, null if not mentioned\n"
    "- work_mode: remote if mostly remote, hybrid if a regular mix, onsite if office-based\n"
    "- skills: the named tools, languages and techniques, at most 5, in the order they appear"
)


def prompt_json(llm: LLM, text: str, max_retries: int = 2) -> tuple[JobPosting | None, int]:
    system = RULES + "\n\nReply with a single JSON object and nothing else. Keys: " + ", ".join(JobPosting.model_fields)
    messages = [{"role": "user", "content": text}]
    for attempt in range(max_retries + 1):
        resp = llm.create(system=system, messages=messages, output_config={"effort": "low"}, max_tokens=2048)
        raw = text_of(resp)
        try:
            # models sometimes wrap JSON in a code fence even when asked not to
            cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip())
            return JobPosting.model_validate_json(cleaned), attempt
        except ValidationError as err:
            # feed the exact error back; this fixes most failures on the second try
            messages += [
                {"role": "assistant", "content": raw},
                {"role": "user", "content": f"That didn't validate:\n{err}\nReply with corrected JSON only."},
            ]
    return None, max_retries


def json_schema(llm: LLM, text: str) -> tuple[JobPosting | None, int]:
    resp = llm.create(
        system=RULES,
        messages=[{"role": "user", "content": text}],
        output_config={"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}},
        max_tokens=2048,
    )
    try:
        return JobPosting.model_validate_json(text_of(resp)), 0
    except ValidationError:
        return None, 0


TOOL = {
    "name": "save_job_posting",
    "description": "Save the structured fields of one job posting.",
    "strict": True,
    "input_schema": SCHEMA,
}


def strict_tool(llm: LLM, text: str) -> tuple[JobPosting | None, int]:
    resp = llm.create(
        system=RULES + "\n\nAlways save the result with the save_job_posting tool.",
        messages=[{"role": "user", "content": text}],
        tools=[TOOL],
        tool_choice={"type": "auto"},  # forcing a specific tool is not supported on the newest models
        output_config={"effort": "low"},
        max_tokens=2048,
    )
    for block in resp.content:
        if block.type == "tool_use" and block.name == TOOL["name"]:
            try:
                return JobPosting.model_validate(block.input), 0
            except ValidationError:
                return None, 0
    return None, 0


METHODS = {"prompt_json": prompt_json, "json_schema": json_schema, "strict_tool": strict_tool}


def score(pred: JobPosting | None, gold: dict) -> dict[str, float]:
    """Per-field score in [0, 1]. Skills use overlap, location only needs the main place right."""
    fields = list(JobPosting.model_fields)
    if pred is None:
        return {f: 0.0 for f in fields}
    p = pred.model_dump()
    out = {}
    for f in fields:
        if f == "skills":
            a = {s.lower() for s in p[f]}
            b = {s.lower() for s in gold[f]}
            out[f] = len(a & b) / len(a | b) if a | b else 1.0
        elif f == "location":
            main_place = gold[f].split(",")[0].lower()
            out[f] = float(main_place in p[f].lower())
        elif isinstance(gold[f], str):
            out[f] = float(p[f] is not None and p[f].strip().lower() == gold[f].lower())
        else:
            out[f] = float(p[f] == gold[f])
    return out


def main() -> None:
    llm = LLM()
    rows = [json.loads(line) for line in (HERE / "postings.jsonl").read_text().splitlines() if line.strip()]
    report = [f"# Results ({llm.model})", "", "| method | valid outputs | retries | mean field score | cost |",
              "|---|---|---|---|---|"]
    field_table = {}
    for name, fn in METHODS.items():
        cost0 = llm.usage.cost
        valid, retries, field_scores = 0, 0, []
        for row in rows:
            pred, tries = fn(llm, row["text"])
            valid += pred is not None
            retries += tries
            field_scores.append(score(pred, row["gold"]))
        per_field = {f: sum(s[f] for s in field_scores) / len(rows) for f in field_scores[0]}
        mean = sum(per_field.values()) / len(per_field)
        field_table[name] = per_field
        report.append(f"| {name} | {valid}/{len(rows)} | {retries} | {mean:.3f} | ${llm.usage.cost - cost0:.4f} |")
        print(f"{name:12s} valid {valid}/{len(rows)}  retries {retries}  field score {mean:.3f}")

    report += ["", "## Per field", "", "| field | " + " | ".join(METHODS) + " |", "|---|" + "---|" * len(METHODS)]
    for f in JobPosting.model_fields:
        report.append(f"| {f} | " + " | ".join(f"{field_table[m][f]:.2f}" for m in METHODS) + " |")
    (HERE / "results.md").write_text("\n".join(report) + "\n")
    print(f"\n{llm.usage.summary()}\nwrote results.md")


if __name__ == "__main__":
    main()
