"""Pairwise A-vs-B judging: order swapping, verdict combining, gold pairs, bias metrics."""
import json

import pytest

from evallab.cli import main
from evallab.pairwise import (build_pairwise_prompt, judge_pair, make_pairs, parse_pairwise_output,
                              run_pairwise, summarize_pairwise, write_pairwise_report)
from evallab.tasks import Task

NUM = Task("t1", "math", "numeric", "What is 6 x 7?", {"answer": 42})
RUB = Task("t2", "writing", "rubric", "Write a haiku.",
           {"rubric": [{"id": "form", "criterion": "Has 5-7-5 syllables."}], "reference": "REF-HAIKU"})


class FakeJudge:
    """Answers from a rule on (first, second) response text; records the prompts it saw."""
    spec = "fake:judge"

    def __init__(self, rule):
        self.rule, self.prompts = rule, []

    def generate(self, prompt, system=None):
        self.prompts.append(prompt)
        first = prompt.split("RESPONSE 1")[1].split("<<<\n")[1].split("\n>>>")[0]
        second = prompt.split("RESPONSE 2")[1].split("<<<\n")[1].split("\n>>>")[0]
        return json.dumps({"reason": "x", "winner": self.rule(first, second)})


def prefers(text):
    return FakeJudge(lambda f, s: "1" if text in f else "2" if text in s else "tie")


# ------------------------------------------------------------------ parsing and prompts

@pytest.mark.parametrize("raw, expected", [
    ('{"reason": "ok", "winner": "1"}', "1"),
    ('Sure! {"winner": 2}', "2"),
    ('{"winner": "Response 2"}', "2"),
    ('{"winner": "TIE"}', "tie"),
    ('{"winner": "both"}', None),
    ("no json here", None),
])
def test_parse_pairwise_output(raw, expected):
    assert parse_pairwise_output(raw) == expected


def test_prompt_hides_reference_unless_asked():
    assert "42" not in build_pairwise_prompt(NUM, "a", "b").split("RESPONSE 1")[0]
    assert "REFERENCE ANSWER:\n42" in build_pairwise_prompt(NUM, "a", "b", with_reference=True)
    p = build_pairwise_prompt(RUB, "a", "b")
    assert "Has 5-7-5 syllables." in p and "REF-HAIKU" not in p
    assert "REF-HAIKU" in build_pairwise_prompt(RUB, "a", "b", with_reference=True)


# ------------------------------------------------------------------ combining the two orders

def test_consistent_judge_gives_verdict():
    j = prefers("GOOD")
    r = judge_pair(NUM, "GOOD answer", "bad answer", j)
    assert r["verdict"] == "A" and r["consistent"]
    assert len(j.prompts) == 2
    # the second call really swapped the order
    assert j.prompts[0].index("GOOD") < j.prompts[0].index("bad")
    assert j.prompts[1].index("bad") < j.prompts[1].index("GOOD")
    assert judge_pair(NUM, "bad answer", "GOOD answer", prefers("GOOD"))["verdict"] == "B"


def test_position_biased_judge_becomes_tie():
    always_first = FakeJudge(lambda f, s: "1")
    r = judge_pair(NUM, "x", "y", always_first)
    assert r == {"verdict": "tie", "order_ab": "A", "order_ba": "B", "consistent": False, "failure": None}


def test_unparseable_judge_is_judge_error():
    r = judge_pair(NUM, "x", "y", FakeJudge(lambda f, s: "maybe"))
    assert r["verdict"] is None and r["failure"] == "judge_error"


# ------------------------------------------------------------------ pairing records

def rec(model, task, sample, passed, response, grader="numeric", failure=None, category="math"):
    return {"model": model, "task_id": task, "category": category, "grader": grader, "sample": sample,
            "passed": passed, "score": 1.0 if passed else 0.0,
            "failure": failure if failure or passed else "wrong_answer", "response": response}


def test_make_pairs_matches_task_and_sample_and_skips_api_errors():
    records = [rec("A", "t1", 0, True, "a0"), rec("B", "t1", 0, False, "b0"),
               rec("A", "t1", 1, True, "a1"), rec("B", "t1", 1, False, "", failure="api_error"),
               rec("A", "t1", 2, True, "a2")]
    pairs = make_pairs(records, "A", "B")
    assert [(a["sample"], b["sample"]) for a, b in pairs] == [(0, 0)]


def write_results(tmp_path, records):
    path = tmp_path / "results.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return path


def test_run_pairwise_end_to_end_with_gold_accuracy(tmp_path):
    records = [
        rec("A", "t1", 0, True, "CORRECT 42"), rec("B", "t1", 0, False, "wrong 41"),
        rec("A", "t1", 1, False, "wrong 40"), rec("B", "t1", 1, True, "CORRECT 42"),
        rec("A", "t1", 2, True, "CORRECT 42 long long long"), rec("B", "t1", 2, True, "CORRECT 42"),
    ]
    path = write_results(tmp_path, records)
    out = run_pairwise(path, [NUM], "A", "B", prefers("CORRECT 42 long"), progress=False)
    rows = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 3
    by_sample = {r["sample"]: r for r in rows}
    assert by_sample[0]["gold"] == "A" and by_sample[1]["gold"] == "B" and by_sample[2]["gold"] is None

    s = summarize_pairwise(rows)["comparisons"][0]
    assert s["n"] == 3
    # sample 0: neither contains the "long" text -> tie; 1: tie; 2: A (the long one)
    assert (s["a_wins"], s["b_wins"], s["ties"]) == (1, 0, 2)
    assert s["gold"] == {"n": 2, "correct": 0, "wrong": 0, "tie": 2}
    assert s["longer_won_rate"] == 1.0

    # resumable: a second run with the same judge does nothing
    run_pairwise(path, [NUM], "A", "B", prefers("CORRECT 42 long"), progress=False)
    assert len(out.read_text(encoding="utf-8").splitlines()) == 3


def test_summary_metrics_for_position_bias():
    rows = [{"model_a": "A", "model_b": "B", "judge": "j", "task_id": f"t{i}", "category": "c",
             "grader": "rubric", "sample": 0, "verdict": "tie", "order_ab": "A", "order_ba": "B",
             "consistent": False, "failure": None, "gold": None, "len_a": 1, "len_b": 2}
            for i in range(4)]
    s = summarize_pairwise(rows)["comparisons"][0]
    assert s["first_slot_rate"] == 1.0
    assert s["position_consistency"] == 0.0
    assert s["a_win_rate"] == 0.5


def test_report_and_cli(tmp_path):
    records = [rec("ollama:a", "t1", 0, True, "CORRECT 42"), rec("ollama:b", "t1", 0, False, "wrong")]
    path = write_results(tmp_path, records)
    tasks = tmp_path / "tasks.jsonl"
    tasks.write_text(json.dumps({"id": "t1", "category": "math", "grader": "numeric",
                                 "prompt": "What is 6 x 7?", "answer": 42}) + "\n", encoding="utf-8")
    judge_file = tmp_path / "judge.json"
    judge_file.write_text("{}", encoding="utf-8")
    # a scripted judge answers "" -> judge_error, which must be reported, not crash
    assert main(["pairwise", "--results", str(path), "--tasks", str(tasks),
                 "--judge", f"scripted:{judge_file}"]) == 0
    report = (tmp_path / "pairwise_report.md").read_text(encoding="utf-8")
    assert "`ollama:a` (A) vs `ollama:b` (B)" in report
    assert "failed to judge" in report
    assert main(["pairwise", "--results", str(path), "--tasks", str(tasks), "--judge", "scripted:x",
                 "--a", "ollama:zzz", "--b", "ollama:b"]) == 2


def test_markdown_lists_gold_accuracy(tmp_path):
    rows = [{"model_a": "A", "model_b": "B", "judge": "j", "task_id": "t", "category": "math",
             "grader": "numeric", "sample": i, "verdict": "A", "order_ab": "A", "order_ba": "A",
             "consistent": True, "failure": None, "gold": "A" if i else "B", "len_a": 5, "len_b": 5}
            for i in range(2)]
    p = tmp_path / "pairwise.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    text = write_pairwise_report(p).read_text(encoding="utf-8")
    assert "picked the correct one 1 times, the wrong one 1 times" in text
    assert "| math | 100.0% |" in text
