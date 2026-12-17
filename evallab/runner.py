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


def build_prompt(task: Task) -> str:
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
