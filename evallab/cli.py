"""Command line interface.

    python -m evallab run    --models ollama:llama3.2 ollama:qwen2.5:7b --tasks tasks --k 3 --out runs/demo
    python -m evallab report --results runs/demo/results.jsonl --k 1 3
    python -m evallab check  --tasks tasks
    python -m evallab pairwise --results runs/demo/results.jsonl --judge ollama:qwen2.5:3b
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter

from .models import load_model
from .pairwise import run_pairwise, write_pairwise_report
from .report import load_results, write_label_sheet, write_report
from .runner import regrade, run
from .tasks import load_tasks


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="evallab", description="Small, honest LLM evaluation harness.")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="generate and grade responses")
    r.add_argument("--models", nargs="+", required=True, help="model specs, e.g. ollama:llama3.2")
    r.add_argument("--tasks", default="tasks", help="a .jsonl file or a folder of them")
    r.add_argument("--out", required=True, help="output folder (resumable)")
    r.add_argument("--k", type=int, default=1, help="samples per task per model")
    r.add_argument("--judge", help="model spec used as LLM judge for rubric tasks")
    r.add_argument("--temperature", type=float, default=0.7)
    r.add_argument("--max-tokens", type=int, default=1024)
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--code-timeout", type=float, default=10.0)
    r.add_argument("--only", nargs="*", help="only these categories")

    rep = sub.add_parser("report", help="build report.md and summary.json from results")
    rep.add_argument("--results", required=True)
    rep.add_argument("--k", type=int, nargs="+", default=[1])
    rep.add_argument("--human-labels", help="JSONL of {model, task_id, sample, human_pass}")

    lab = sub.add_parser("labels", help="write labels_todo.jsonl of rubric samples for human labelling")
    lab.add_argument("--results", required=True)

    rg = sub.add_parser("regrade", help="re-score stored responses with the current graders (no model calls)")
    rg.add_argument("--results", required=True)
    rg.add_argument("--tasks", default="tasks")
    rg.add_argument("--k", type=int, nargs="+", default=[1])

    pw = sub.add_parser("pairwise", help="judge two models' stored responses head to head (A vs B)")
    pw.add_argument("--results", required=True)
    pw.add_argument("--judge", required=True, help="model spec used as the pairwise judge")
    pw.add_argument("--a", help="model A spec as it appears in results (default: first of exactly two)")
    pw.add_argument("--b", help="model B spec (default: second of exactly two)")
    pw.add_argument("--tasks", default="tasks")
    pw.add_argument("--only", nargs="*", help="only these categories")
    pw.add_argument("--out", help="pairwise JSONL (default: pairwise.jsonl next to results)")
    pw.add_argument("--with-reference", action="store_true",
                    help="show the judge the reference answer (default: judge must decide correctness)")
    pw.add_argument("--workers", type=int, default=2)

    c = sub.add_parser("check", help="validate task files")
    c.add_argument("--tasks", default="tasks")

    a = p.parse_args(argv)

    if a.cmd == "check":
        tasks = load_tasks(a.tasks)
        counts = Counter((t.category, t.grader) for t in tasks)
        print(f"{len(tasks)} valid tasks")
        width = max(len(cat) for cat, _ in counts)
        for (cat, grader), n in sorted(counts.items()):
            print(f"  {cat:<{width}}  {grader:<12} {n}")
        return 0

    if a.cmd == "run":
        tasks = load_tasks(a.tasks)
        if a.only:
            tasks = [t for t in tasks if t.category in set(a.only)]
        models = [load_model(s, a.temperature, a.max_tokens) for s in a.models]
        judge = load_model(a.judge, temperature=0.0, max_tokens=1024) if a.judge else None
        if any(t.grader == "rubric" for t in tasks) and judge is None:
            print("warning: rubric tasks present but no --judge given; they will be excluded", file=sys.stderr)
        path = run(models, tasks, a.out, k=a.k, judge=judge, workers=a.workers, code_timeout=a.code_timeout)
        print(f"\nresults: {path}")
        report = write_report(path, k_values=tuple(sorted({1, a.k})))
        print(f"report:  {report}")
        return 0

    if a.cmd == "regrade":
        changed = regrade(a.results, load_tasks(a.tasks))
        print("regrade: " + ", ".join(f"{k}={v}" for k, v in changed.items()))
        report = write_report(a.results, k_values=tuple(a.k))
        print(f"report:  {report}")
        return 0

    if a.cmd == "pairwise":
        models = sorted({r["model"] for r in load_results(a.results)})
        model_a, model_b = a.a, a.b
        if not (model_a and model_b):
            if len(models) != 2:
                print(f"results contain {len(models)} models; choose two with --a and --b: {models}",
                      file=sys.stderr)
                return 2
            model_a, model_b = models
        for m in (model_a, model_b):
            if m not in models:
                print(f"{m!r} not in results; available: {models}", file=sys.stderr)
                return 2
        tasks = load_tasks(a.tasks)
        if a.only:
            tasks = [t for t in tasks if t.category in set(a.only)]
        judge = load_model(a.judge, temperature=0.0, max_tokens=512)
        path = run_pairwise(a.results, tasks, model_a, model_b, judge, out_path=a.out,
                            workers=a.workers, with_reference=a.with_reference)
        print(f"\npairwise: {path}")
        print(f"report:   {write_pairwise_report(path)}")
        return 0

    if a.cmd == "labels":
        out = write_label_sheet(a.results)
        print(f"wrote {out}: set human_pass to true/false on each line, then run report --human-labels")
        return 0

    if a.cmd == "report":
        report = write_report(a.results, k_values=tuple(a.k), human_labels_path=a.human_labels)
        print(report.read_text())
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
