"""Run models over tasks, k samples each, and stream graded records to JSONL.

Records are appended as they finish, and an interrupted run can be resumed:
anything already in results.jsonl is skipped.
"""
from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .graders import grade
from .models import Model, ModelError, ScriptedModel
from .tasks import Task

SYSTEM_PROMPT = "You are a careful expert. Follow the output format exactly."

FORMAT_HINTS = {
    "exact_match": "\n\nThink step by step, then end with a final line of the form:\nAnswer: <answer>",
    "numeric": "\n\nThink step by step, then end with a final line of the form:\nAnswer: <number>",
    "unit_tests": "\n\nReturn the complete solution in a single ```python code block. "
                  "Do not include tests or example usage.",
    "rubric": "",
}


# Hindi tasks get Hindi instructions, so the prompt itself does not push the model into English.
FORMAT_HINTS_HI = {
    "exact_match": "\n\nहिंदी में चरण-दर-चरण सोचिए, फिर आख़िरी पंक्ति इस रूप में लिखिए:\nउत्तर: <उत्तर>",
    "numeric": "\n\nहिंदी में चरण-दर-चरण सोचिए, फिर आख़िरी पंक्ति इस रूप में लिखिए:\nउत्तर: <संख्या>",
    "rubric": "",
}


def build_prompt(task: Task) -> str:
    if task.spec.get("expect_script") == "devanagari" and task.grader in FORMAT_HINTS_HI:
        return task.prompt + FORMAT_HINTS_HI[task.grader]
    return task.prompt + FORMAT_HINTS[task.grader]


def _call(model: Model, task: Task, sample: int) -> str:
    prompt = build_prompt(task)
    if isinstance(model, ScriptedModel):
        return model.generate(prompt, SYSTEM_PROMPT, task_id=task.id, sample=sample)
    return model.generate(prompt, SYSTEM_PROMPT)


def _done_keys(results_path: Path) -> set[tuple[str, str, int]]:
    if not results_path.exists():
        return set()
    keys = set()
    for line in results_path.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            keys.add((r["model"], r["task_id"], r["sample"]))
    return keys


def run(models: list[Model], tasks: list[Task], out_dir: str | Path, k: int = 1,
        judge: Model | None = None, workers: int = 4, code_timeout: float = 10.0,
        progress: bool = True) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "results.jsonl"
    done = _done_keys(results_path)

    jobs = [(m, t, s) for m in models for t in tasks for s in range(k)
            if (m.spec, t.id, s) not in done]
    meta = {"models": [m.spec for m in models], "judge": judge.spec if judge else None,
            "k": k, "n_tasks": len(tasks), "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (out_dir / "run.json").write_text(json.dumps(meta, indent=2))

    lock = threading.Lock()
    total, finished = len(jobs), 0

    def work(model: Model, task: Task, sample: int) -> dict:
        t0 = time.time()
        try:
            response = _call(model, task, sample)
            g = grade(task, response, judge=judge, code_timeout=code_timeout)
            score, passed, failure, details = g.score, g.passed, g.failure, g.details
        except ModelError as e:
            response, score, passed, failure, details = "", None, False, "api_error", {"error": str(e)[:500]}
        return {"model": model.spec, "task_id": task.id, "category": task.category,
                "grader": task.grader, "sample": sample, "score": score, "passed": passed,
                "failure": failure, "details": details, "response": response,
                "latency_s": round(time.time() - t0, 3)}

    with results_path.open("a") as f, ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = [pool.submit(work, *job) for job in jobs]
        for fut in as_completed(futures):
            rec = fut.result()
            with lock:
                f.write(json.dumps(rec) + "\n")
                f.flush()
                finished += 1
                if progress:
                    mark = "PASS" if rec["passed"] else (rec["failure"] or "FAIL")
                    print(f"[{finished}/{total}] {rec['model']:<28} {rec['task_id']:<24} "
                          f"s{rec['sample']} {mark}", flush=True)
    return results_path


def regrade(results_path: str | Path, tasks: list[Task], code_timeout: float = 10.0) -> dict:
    """Re-score stored responses with the current graders, without calling any model.

    Use after fixing a grader bug. Rubric records keep their stored judge verdicts (re-judging
    would need the judge model); API errors stay excluded. The original file is kept as
    results.before-regrade.jsonl. Returns counts of records whose verdict changed.
    """
    results_path = Path(results_path)
    by_id = {t.id: t for t in tasks}
    records = [json.loads(ln) for ln in results_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    changed = {"unchanged": 0, "to_pass": 0, "to_fail": 0, "relabelled": 0, "kept": 0}
    out = []
    for r in records:
        task = by_id.get(r["task_id"])
        if task is None or r["grader"] == "rubric" or r["failure"] == "api_error":
            changed["kept"] += 1
            out.append(r)
            continue
        g = grade(task, r["response"], code_timeout=code_timeout)
        if g.passed != r["passed"]:
            changed["to_pass" if g.passed else "to_fail"] += 1
        elif g.failure != r["failure"]:
            changed["relabelled"] += 1
        else:
            changed["unchanged"] += 1
        out.append({**r, "score": g.score, "passed": g.passed, "failure": g.failure, "details": g.details})
    backup = results_path.with_name("results.before-regrade.jsonl")
    if not backup.exists():
        backup.write_text(results_path.read_text(encoding="utf-8"), encoding="utf-8")
    results_path.write_text("".join(json.dumps(r) + "\n" for r in out), encoding="utf-8")
    return changed
