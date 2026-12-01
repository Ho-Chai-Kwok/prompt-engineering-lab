import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common.fake import FakeClient, response, text_block  # noqa: E402
from common.llm import LLM  # noqa: E402
from run import FEW_SHOT, load_tickets, parse_label, run_strategy, write_report  # noqa: E402


def test_parse_label():
    assert parse_label("billing") == "billing"
    assert parse_label("Label: Feature_Request") == "feature_request"
    assert parse_label("<reasoning>could be a bug</reasoning><label>account</label>") == "account"
    assert parse_label("no idea") is None


def test_dataset_is_balanced_and_separate_from_examples():
    tickets = load_tickets()
    assert len(tickets) == 40
    assert {t["label"] for t in tickets} == {"billing", "bug", "feature_request", "account", "other"}
    texts = {t["text"] for t in tickets}
    assert not any(example in texts for example, _ in FEW_SHOT)


def test_run_strategy_scores_and_tracks_usage(tmp_path):
    tickets = load_tickets()[:5]
    answers = [t["label"] for t in tickets]
    answers[0] = "other"  # one wrong answer
    client = FakeClient([response(text_block(a)) for a in answers])
    llm = LLM(client=client, model="claude-opus-5-5")
    result = run_strategy(llm, "zero_shot", tickets)
    assert result["accuracy"] == 0.8
    assert result["cost"] > 0
    assert client.requests[0]["fallbacks"] == "default"
    assert client.requests[0]["output_config"] == {"effort": "low"}
    write_report([result], "test", tmp_path / "r.md")
    assert "zero_shot" in (tmp_path / "r.md").read_text()
