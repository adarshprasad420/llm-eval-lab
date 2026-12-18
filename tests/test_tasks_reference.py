"""Sanity-check the task set itself: a wrong test or answer key silently corrupts every result."""
from pathlib import Path

import pytest

from evallab.graders import grade
from evallab.tasks import load_tasks
from reference_solutions import REFERENCE

TASKS = load_tasks(Path(__file__).parent.parent / "tasks")


@pytest.mark.parametrize("task", [t for t in TASKS if t.grader == "unit_tests"], ids=lambda t: t.id)
def test_reference_solution_passes_all_tests(task):
    assert task.id in REFERENCE, f"add a reference solution for {task.id}"
    g = grade(task, f"```python\n{REFERENCE[task.id]}\n```")
    assert g.passed, g.details


@pytest.mark.parametrize("task", [t for t in TASKS if t.grader in ("numeric", "exact_match")], ids=lambda t: t.id)
def test_answer_key_grades_itself_correct(task):
    ans = task.spec["answer"]
    ans = ans[0] if isinstance(ans, list) else ans
    # Hindi tasks require a Devanagari response, so the reasoning line must be Hindi too.
    reasoning = "हल: चरण-दर-चरण गणना की गई।" if task.spec.get("expect_script") == "devanagari" else "Reasoning..."
    g = grade(task, f"{reasoning}\nAnswer: {ans}")
    assert g.passed, g.details
