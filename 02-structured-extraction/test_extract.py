import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from common.fake import FakeClient, response, text_block, tool_block  # noqa: E402
from common.llm import LLM  # noqa: E402
from extract import SCHEMA, JobPosting, json_schema, prompt_json, score, strict_tool  # noqa: E402

GOLD = json.loads((HERE / "postings.jsonl").read_text().splitlines()[0])["gold"]


def llm_with(replies):
    client = FakeClient(replies)
    return LLM(client=client, model="claude-opus-5-5"), client


def test_gold_labels_match_the_schema():
    for line in (HERE / "postings.jsonl").read_text().splitlines():
        JobPosting.model_validate(json.loads(line)["gold"])
    assert set(SCHEMA["required"]) == set(GOLD)


def test_prompt_json_retries_with_the_validation_error():
    bad = text_block('{"title": "x"}')
    good = text_block("```json\n" + json.dumps(GOLD) + "\n```")
    llm, client = llm_with([response(bad), response(good)])
    pred, retries = prompt_json(llm, "posting")
    assert pred is not None and retries == 1
    assert "didn't validate" in client.requests[1]["messages"][-1]["content"]


def test_json_schema_sends_the_schema():
    llm, client = llm_with([response(text_block(json.dumps(GOLD)))])
    pred, _ = json_schema(llm, "posting")
    assert pred.company == GOLD["company"]
    assert client.requests[0]["output_config"]["format"]["schema"] is SCHEMA


def test_strict_tool_reads_tool_input():
    llm, client = llm_with([response(tool_block("save_job_posting", GOLD), stop_reason="tool_use")])
    pred, _ = strict_tool(llm, "posting")
    assert pred.salary_max == GOLD["salary_max"]
    assert client.requests[0]["tools"][0]["strict"] is True


def test_scoring():
    perfect = score(JobPosting.model_validate(GOLD), GOLD)
    assert all(v == 1.0 for v in perfect.values())
    wrong = JobPosting.model_validate({**GOLD, "salary_min": 1, "skills": ["SQL"], "location": "Manchester"})
    s = score(wrong, GOLD)
    assert s["salary_min"] == 0 and s["location"] == 1 and abs(s["skills"] - 1 / 3) < 1e-9
    assert sum(score(None, GOLD).values()) == 0
