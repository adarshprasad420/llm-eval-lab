import math

import pytest

from evallab.report import cohens_kappa, pass_at_k, summarize, to_markdown


def test_pass_at_k_known_values():
    assert pass_at_k(5, 0, 1) == 0.0
    assert pass_at_k(5, 5, 3) == 1.0
    assert pass_at_k(2, 1, 1) == 0.5
    assert math.isclose(pass_at_k(10, 3, 5), 1 - 21 / 252)
    with pytest.raises(ValueError):
        pass_at_k(2, 1, 3)


def test_cohens_kappa():
    assert cohens_kappa([True, False, True, False], [True, False, True, False]) == 1.0
    assert math.isclose(cohens_kappa([True, True, False, False], [True, False, True, False]), 0.0)


def rec(model, task, sample, passed, failure=None, score=None, grader="numeric", category="math"):
    return {"model": model, "task_id": task, "sample": sample, "passed": passed,
            "score": (1.0 if passed else 0.0) if score is None and failure not in ("api_error", "judge_error") else score,
            "failure": failure, "grader": grader, "category": category}


def test_summarize_excludes_infra_errors_and_computes_pass_at_k():
    records = [
        rec("m", "t1", 0, True), rec("m", "t1", 1, False, "wrong_answer"),
        rec("m", "t2", 0, False, "wrong_answer"), rec("m", "t2", 1, False, "format_error"),
        rec("m", "t3", 0, False, "api_error"),
    ]
    s = summarize(records, k_values=(1, 2))
    m = s["models"]["m"]
    assert m["n"] == 4
    assert m["pass_rate"] == 0.25
    assert m["pass@1"] == 0.25          # mean over t1 (0.5) and t2 (0.0)
    assert m["pass@2"] == 0.5           # t1 passes with 2 tries, t2 never
    assert s["excluded"] == {"api_error": 1}
    assert m["failures"] == {"wrong_answer": 2, "format_error": 1}
    assert "| `m` |" in to_markdown(s)


def test_judge_human_agreement():
    records = [rec("m", f"r{i}", 0, p, None if p else "rubric_miss", grader="rubric")
               for i, p in enumerate([True, True, False, False])]
    human = [{"model": "m", "task_id": f"r{i}", "sample": 0, "human_pass": h}
             for i, h in enumerate([True, False, False, False])]
    a = summarize(records, human_labels=human)["judge_human_agreement"]
    assert a["n"] == 4 and a["percent_agreement"] == 0.75
