"""Aggregate graded records into metrics and a Markdown report.

Metrics:
  * mean score and pass rate per model, with a 95% bootstrap confidence interval
  * pass@k with the unbiased estimator from Chen et al. (2021), "Evaluating LLMs Trained on Code"
  * per-category scores, failure-mode breakdown, hardest tasks
  * optional LLM-judge vs human agreement (percent agreement and Cohen's kappa)
"""
from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from math import comb
from pathlib import Path
from statistics import mean

from .graders import FAILURE_MODES

EXCLUDED = {"api_error", "judge_error"}  # not the model's fault -> excluded from scores


def load_results(path: str | Path) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def pass_at_k(n: int, c: int, k: int) -> float:
    """Probability that at least one of k samples (drawn from n, c correct) passes."""
    if k > n:
        raise ValueError("k cannot exceed the number of samples n")
    if n - c < k:
        return 1.0
    return 1.0 - comb(n - c, k) / comb(n, k)


def bootstrap_ci(values: list[float], iters: int = 2000, seed: int = 0) -> tuple[float, float]:
    if not values:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    n = len(values)
    means = sorted(mean(rng.choices(values, k=n)) for _ in range(iters))
    return means[int(0.025 * iters)], means[int(0.975 * iters) - 1]


def cohens_kappa(a: list[bool], b: list[bool]) -> float:
    """Agreement between two binary raters, corrected for chance."""
    if len(a) != len(b) or not a:
        raise ValueError("need two equal-length, non-empty label lists")
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def summarize(records: list[dict], k_values: tuple[int, ...] = (1,), human_labels: list[dict] | None = None) -> dict:
    graded = [r for r in records if r["failure"] not in EXCLUDED and r["score"] is not None]
    by_model: dict[str, list[dict]] = defaultdict(list)
    for r in graded:
        by_model[r["model"]].append(r)

    models = {}
    for model, rs in sorted(by_model.items()):
        scores = [r["score"] for r in rs]
        passes = [1.0 if r["passed"] else 0.0 for r in rs]
        per_task: dict[str, list[bool]] = defaultdict(list)
        for r in rs:
            per_task[r["task_id"]].append(r["passed"])
        pk = {}
        for k in k_values:
            eligible = [v for v in per_task.values() if len(v) >= k]
            if eligible:
                pk[f"pass@{k}"] = mean(pass_at_k(len(v), sum(v), k) for v in eligible)
        cats: dict[str, list[float]] = defaultdict(list)
        for r in rs:
            cats[r["category"]].append(r["score"])
        models[model] = {
            "n": len(rs),
            "mean_score": mean(scores),
            "pass_rate": mean(passes),
            "pass_rate_ci95": bootstrap_ci(passes),
            **pk,
            "by_category": {c: mean(v) for c, v in sorted(cats.items())},
            "failures": dict(Counter(r["failure"] for r in rs if r["failure"]).most_common()),
        }

    excluded = Counter(r["failure"] for r in records if r["failure"] in EXCLUDED)

    task_pass: dict[str, list[bool]] = defaultdict(list)
    for r in graded:
        task_pass[r["task_id"]].append(r["passed"])
    hardest = sorted(((t, mean(v)) for t, v in task_pass.items()), key=lambda x: x[1])[:5]

    agreement = None
    if human_labels:
        judged = {(r["model"], r["task_id"], r["sample"]): r["passed"]
                  for r in graded if r["grader"] == "rubric"}
        pairs = [(judged[key], bool(h["human_pass"])) for h in human_labels
                 if h.get("human_pass") is not None
                 and (key := (h["model"], h["task_id"], h["sample"])) in judged]
        if pairs:
            j, h = [p[0] for p in pairs], [p[1] for p in pairs]
            agreement = {"n": len(pairs), "percent_agreement": mean(x == y for x, y in pairs),
                         "cohens_kappa": cohens_kappa(j, h)}

    return {"models": models, "excluded": dict(excluded), "hardest_tasks": hardest,
            "judge_human_agreement": agreement}


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def to_markdown(summary: dict, title: str = "LLM Evaluation Report") -> str:
    models = summary["models"]
    out = [f"# {title}", ""]
    if not models:
        return "\n".join(out + ["No graded results."])

    pk_cols = sorted({k for m in models.values() for k in m if k.startswith("pass@")},
                     key=lambda s: int(s.split("@")[1]))
    out += ["## Overall", "",
            "| Model | N | Mean score | Pass rate (95% CI) | " + " | ".join(pk_cols) + " |",
            "|---|---:|---:|---:|" + "---:|" * len(pk_cols)]
    for name, m in sorted(models.items(), key=lambda kv: -kv[1]["mean_score"]):
        lo, hi = m["pass_rate_ci95"]
        pk = " | ".join(_pct(m[c]) if c in m else "-" for c in pk_cols)
        out.append(f"| `{name}` | {m['n']} | {m['mean_score']:.3f} | {_pct(m['pass_rate'])} "
                   f"({_pct(lo)}-{_pct(hi)}) | {pk} |")

    cats = sorted({c for m in models.values() for c in m["by_category"]})
    out += ["", "## Mean score by category", "",
            "| Model | " + " | ".join(cats) + " |", "|---|" + "---:|" * len(cats)]
    for name, m in models.items():
        out.append(f"| `{name}` | " + " | ".join(
            f"{m['by_category'][c]:.2f}" if c in m["by_category"] else "-" for c in cats) + " |")

    modes = sorted({f for m in models.values() for f in m["failures"]})
    if modes:
        out += ["", "## Failure modes (count of failed samples)", "",
                "| Model | " + " | ".join(modes) + " |", "|---|" + "---:|" * len(modes)]
        for name, m in models.items():
            out.append(f"| `{name}` | " + " | ".join(str(m["failures"].get(f, 0)) for f in modes) + " |")
        out += ["", "Legend: " + "; ".join(f"**{f}**: {FAILURE_MODES[f]}" for f in modes if f in FAILURE_MODES)]

    if summary["hardest_tasks"]:
        out += ["", "## Hardest tasks (lowest pass rate across all models)", ""]
        out += [f"- `{t}`: {_pct(p)}" for t, p in summary["hardest_tasks"]]

    if summary["excluded"]:
        out += ["", "## Excluded from scores", ""]
        out += [f"- {f}: {n} ({FAILURE_MODES[f]})" for f, n in summary["excluded"].items()]

    if (a := summary["judge_human_agreement"]):
        out += ["", "## LLM judge vs human labels", "",
                f"- Samples compared: {a['n']}",
                f"- Percent agreement: {_pct(a['percent_agreement'])}",
                f"- Cohen's kappa: {a['cohens_kappa']:.2f}"]
    return "\n".join(out) + "\n"


def write_report(results_path: str | Path, k_values: tuple[int, ...] = (1,),
                 human_labels_path: str | Path | None = None) -> Path:
    results_path = Path(results_path)
    records = load_results(results_path)
    human = load_results(human_labels_path) if human_labels_path else None
    summary = summarize(records, k_values=k_values, human_labels=human)
    out_dir = results_path.parent
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    report = out_dir / "report.md"
    report.write_text(to_markdown(summary))
    return report


def write_label_sheet(results_path: str | Path) -> Path:
    """Write labels_todo.jsonl: one line per rubric-graded sample for a human to label.

    Set "human_pass" to true/false on each line (leave null to skip), then run
    `evallab report --results ... --human-labels <file>` to get judge-human agreement.
    """
    results_path = Path(results_path)
    rows = [r for r in load_results(results_path)
            if r["grader"] == "rubric" and r["failure"] not in EXCLUDED and r["score"] is not None]
    out = results_path.parent / "labels_todo.jsonl"
    with out.open("w") as f:
        for r in sorted(rows, key=lambda r: (r["task_id"], r["model"], r["sample"])):
            f.write(json.dumps({"model": r["model"], "task_id": r["task_id"], "sample": r["sample"],
                                "human_pass": None, "judge_pass": r["passed"],
                                "judge_criteria": r["details"].get("criteria"),
                                "response": r["response"]}) + "\n")
    return out
