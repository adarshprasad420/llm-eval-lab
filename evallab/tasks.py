"""Task schema and loader.

Tasks live in JSONL files (one JSON object per line). Common fields:
    id        unique string
    category  free-form label used for grouping in the report (e.g. "coding", "math")
    grader    one of: exact_match | numeric | unit_tests | rubric
    prompt    what the model sees

Grader-specific fields:
    exact_match  answer: str            (compared after normalising case/space/punctuation)
    numeric      answer: number, tol: float (absolute tolerance, default 1e-6)
    unit_tests   entry_point: str, tests: [str]   each test is a Python assert statement
    rubric       rubric: [{"id", "criterion", "weight"}], reference: str (optional)

Optional for any non-code task:
    expect_script     "devanagari" | "latin"   response must be mostly in this script,
                      checked in code before grading (failure mode: wrong_script)
    min_script_ratio  float, default 0.6        share of letters that must be in that script
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

GRADERS = {"exact_match", "numeric", "unit_tests", "rubric"}
SCRIPTS = {"devanagari", "latin"}
REQUIRED = {
    "exact_match": ["answer"],
    "numeric": ["answer"],
    "unit_tests": ["entry_point", "tests"],
    "rubric": ["rubric"],
}


@dataclass
class Task:
    id: str
    category: str
    grader: str
    prompt: str
    spec: dict = field(default_factory=dict)  # grader-specific fields


def _validate(obj: dict, where: str) -> Task:
    for key in ("id", "category", "grader", "prompt"):
        if key not in obj:
            raise ValueError(f"{where}: missing field {key!r}")
    grader = obj["grader"]
    if grader not in GRADERS:
        raise ValueError(f"{where}: unknown grader {grader!r}; expected one of {sorted(GRADERS)}")
    for key in REQUIRED[grader]:
        if key not in obj:
            raise ValueError(f"{where}: grader {grader!r} needs field {key!r}")
    if grader == "rubric":
        for item in obj["rubric"]:
            if not {"id", "criterion"} <= item.keys():
                raise ValueError(f"{where}: each rubric item needs 'id' and 'criterion'")
    if "expect_script" in obj:
        if obj["expect_script"] not in SCRIPTS:
            raise ValueError(f"{where}: expect_script must be one of {sorted(SCRIPTS)}")
        if grader == "unit_tests":
            raise ValueError(f"{where}: expect_script is not supported for unit_tests tasks")
        ratio = obj.get("min_script_ratio", 0.6)
        if not isinstance(ratio, (int, float)) or not 0 < ratio <= 1:
            raise ValueError(f"{where}: min_script_ratio must be a number in (0, 1]")
    spec = {k: v for k, v in obj.items() if k not in ("id", "category", "grader", "prompt")}
    return Task(obj["id"], obj["category"], grader, obj["prompt"], spec)


def load_tasks(path: str | Path) -> list[Task]:
    """Load tasks from a .jsonl file or every .jsonl file in a directory."""
    path = Path(path)
    files = sorted(path.glob("*.jsonl")) if path.is_dir() else [path]
    tasks: list[Task] = []
    seen: set[str] = set()
    for f in files:
        for n, line in enumerate(f.read_text().splitlines(), 1):
            if not line.strip() or line.lstrip().startswith("//"):
                continue
            where = f"{f.name}:{n}"
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{where}: invalid JSON: {e}") from e
            task = _validate(obj, where)
            if task.id in seen:
                raise ValueError(f"{where}: duplicate task id {task.id!r}")
            seen.add(task.id)
            tasks.append(task)
    if not tasks:
        raise ValueError(f"no tasks found in {path}")
    return tasks
