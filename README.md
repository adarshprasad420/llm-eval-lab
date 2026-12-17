# llm-eval-lab

A small, dependency-free harness for **evaluating LLMs the way AI-training teams do**:
verifiable graders (unit tests as a reward function), rubric-based **LLM-as-judge**,
**failure-mode analysis**, **pass@k**, confidence intervals, and judge-vs-human agreement.

Runs fully locally with free [Ollama](https://ollama.com) models, or against any
OpenAI-compatible API or the Anthropic API.

## Why

Accuracy alone hides *how* models fail. This harness labels every failed sample
(`syntax_error`, `timeout`, `wrong_answer`, `format_error`, `refusal`, `partial`, ...) so you can
see whether a model can't reason, can't follow the output format, or writes code that never runs.

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q                                  # 36 offline tests, no model needed

# Offline dry run with canned answers (checks the pipeline; NOT real results)
evallab run --models scripted:examples/demo_model.json --only coding math logic --k 2 --out runs/dry-run
```

### Real run with free local models

```bash
brew install ollama && ollama serve        # in another terminal
ollama pull llama3.2:3b && ollama pull qwen2.5:3b   # ~4 GB total, fine on 8 GB RAM

evallab run --models ollama:llama3.2:3b ollama:qwen2.5:3b \
            --judge ollama:qwen2.5:3b --k 3 --workers 2 --out runs/local-v1
```

### API models

```bash
export OPENAI_API_KEY=...            # or OPENAI_BASE_URL for Groq/Together/vLLM/LM Studio
export ANTHROPIC_API_KEY=...
evallab run --models openai:<model> anthropic:<model> --judge anthropic:<model> --k 3 --out runs/api-v1
```

Runs are **resumable**: rerun the same command and finished samples are skipped.

## Task format

Tasks are JSONL files in `tasks/`. Validate them with `evallab check --tasks tasks`.

| Grader | Fields | How it scores |
|---|---|---|
| `unit_tests` | `entry_point`, `tests` (Python asserts) | runs code in a subprocess with a timeout; score = fraction of tests passed |
| `numeric` | `answer`, `tol` | parses the `Answer:` line, absolute tolerance |
| `exact_match` | `answer` (string or list) | normalised case/whitespace/punctuation |
| `rubric` | `rubric` [{id, criterion, weight}], `reference`, `pass_threshold` | LLM judge marks each criterion met/not met; weighted score |

Starter set: 20 tasks covering coding (7), math (6), logic (3), and rubric-graded code review,
explanation, RAG grounding (hallucination) and rubric design (4).
Every coding test and answer key is itself verified by `tests/test_tasks_reference.py`.

## Metrics

- **Mean score** and **pass rate** with a 95% bootstrap CI
- **pass@k** using the unbiased estimator from Chen et al. (2021)
- **Per-category** scores and **failure-mode** counts
- **Judge reliability**: run `evallab labels --results runs/<run>/results.jsonl` to get
  `labels_todo.jsonl`, set `human_pass` to true/false on each line, then run
  `evallab report --results runs/<run>/results.jsonl --human-labels labels.jsonl`
  to get percent agreement and **Cohen's kappa** between the LLM judge and you.

API errors and unparseable judge outputs are **excluded** from scores and reported
separately, so infrastructure problems are never counted as model failures.

## Results

**Run `local-v1`, 2026-12-16.** Models: `llama3.2:3b`, `qwen2.5:3b` via Ollama on an 8 GB Apple M2.
Settings: 20 tasks, k = 3 samples, temperature 0.7. Judge: `qwen2.5:3b` (temperature 0).

| Model | N | Mean score | Pass rate (95% CI) | pass@1 | pass@3 |
|---|---:|---:|---:|---:|---:|
| `qwen2.5:3b` | 57 | 0.916 | 87.7% (78.9%-94.7%) | 87.7% | 94.7% |
| `llama3.2:3b` | 57 | 0.779 | 77.2% (66.7%-87.7%) | 77.2% | 89.5% |

| Model | coding | math | logic | code_review* | explanation* | grounding* |
|---|---:|---:|---:|---:|---:|---:|
| `llama3.2:3b` | 0.92 | 0.83 | 0.11 | 1.00 | 1.00 | 1.00 |
| `qwen2.5:3b` | 0.93 | 1.00 | 0.67 | 0.90 | 1.00 | 1.00 |

\* rubric-graded by the LLM judge; see the judge findings below before trusting these.

### Findings

1. **Multi-step logic is the weak spot, not code.** Both models write mostly-correct code (0.92-0.93)
   but fail simple step-tracking: `logic_letter_count` (count the r's in "strawberry raspberry")
   was 0/6, and both models answered "Monday" instead of "Sunday" on the day-offset puzzle by
   mis-anchoring "yesterday". llama3.2's logic score is 0.11.
2. **Sampling more helps llama3.2 a lot:** pass@1 77.2% to pass@3 89.5% (+12.3 points), versus
   +7.0 for qwen2.5, so llama's errors are less consistent and more recoverable with retries.
3. **The 3B judge is too lenient.** Manual review found it passing a 158-word answer on an
   "under 150 words" criterion, and passing "no invented bugs" on code reviews that claimed an
   `IndexError` that cannot occur. Rubric scores near 1.00 are therefore inflated.
   Takeaway: deterministic checks (word counts, formats) belong in code, not in an LLM judge.
4. **Judge confusion on meta-tasks.** On `design_rubric` the response being graded is itself a
   rubric, and the judge graded against the response's criteria instead of ours: 6/6 judge outputs
   were unusable (excluded, not scored as 0). Fixed after this run by fencing the response and
   listing the exact criterion ids in the judge prompt.

Next: hand-label the 18 rubric samples (`evallab labels`) to measure judge-human agreement
(Cohen's kappa), and re-run with a stronger, different-family judge to avoid self-preference
(`qwen2.5:3b` currently grades its own answers).

## Project layout

```
evallab/models.py    adapters: ollama, openai-compatible, anthropic, scripted
evallab/tasks.py     task schema + validation
evallab/graders.py   exact/numeric/unit-test/rubric graders + failure modes
evallab/runner.py    parallel, resumable runner -> results.jsonl
evallab/report.py    pass@k, bootstrap CI, kappa, Markdown report
tasks/               starter task set
tests/               offline test suite
```

## Limitations

- The code grader uses a separate process and a timeout, which is **not a security sandbox**.
  Run untrusted models' code inside a container.
- LLM judges have biases (length, position, self-preference). Measure agreement with human
  labels before trusting rubric scores.
- 20 tasks is a small sample; confidence intervals are wide. Add tasks before drawing conclusions.

## Roadmap

- Multi-turn agentic tasks (tool calls, terminal environments)
- Pairwise preference judging (A vs B) for RLHF-style data
- Contamination checks for public benchmark tasks
