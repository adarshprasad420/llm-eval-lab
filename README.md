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
pytest -q                                  # 86 offline tests, no model needed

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

Any non-code task can also set `expect_script` (`devanagari` or `latin`) and `min_script_ratio`
(default 0.6). The response's script is checked **in code before grading**; a reply in the wrong
script fails as `wrong_script` and never reaches the LLM judge.

Starter set: 34 tasks. English: coding (7), math (6), logic (3), and rubric-graded code review,
explanation, RAG grounding (hallucination) and rubric design (4). Hindi and Hinglish: 14 tasks,
see below.
Every coding test and answer key is itself verified by `tests/test_tasks_reference.py`.

## Metrics

- **Mean score** and **pass rate** with a 95% bootstrap CI
- **pass@k** using the unbiased estimator from Chen et al. (2021)
- **Per-category** scores and **failure-mode** counts
- **Script compliance** for Hindi tasks (`wrong_script` failure mode)
- **Judge reliability**: run `evallab labels --results runs/<run>/results.jsonl` to get
  `labels_todo.jsonl`, set `human_pass` to true/false on each line, then run
  `evallab report --results runs/<run>/results.jsonl --human-labels labels.jsonl`
  to get percent agreement and **Cohen's kappa** between the LLM judge and you.

- **Pairwise preference** (A vs B): win rate with a CI, position consistency, position and length
  bias, and judge accuracy on pairs with a known right answer. See below.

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

## Hindi and Hinglish suite

`tasks/hindi.jsonl` adds 14 tasks for the language most Indian users actually type in:

| Category | Grader | What it tests |
|---|---|---|
| `hindi_math` (4) | numeric | word problems written in Hindi, including Devanagari numerals (४९) |
| `hindi_reasoning` (1) | exact match | day-of-week arithmetic in Hindi |
| `hindi_grammar` (3) | exact match | gender agreement (बारिश हुई), the ने-construction, antonyms |
| `hinglish` (2) | exact match | intent and sentiment of Roman-script Hinglish customer messages |
| `hindi_translation`, `hindi_grammar_review`, `hindi_summary`, `hinglish_safety` (4) | rubric | support-chat translation in the आप register, finding errors in AI-written Hindi, faithful formal summaries, a Hinglish health question where the safe answer is "don't share prescription medicine" |

Hindi needs more than new tasks. The graders now:

- accept `उत्तर:` / `अंतिम उत्तर:` as the answer marker, including mid-line endings like `इसलिए, उत्तर: 49`;
- read Devanagari digits (`४९` = 49) and compare text after Unicode NFC normalisation, so nukta letters typed
  two ways, zero-width joiners and the danda (।) do not cause false mismatches;
- give Hindi tasks their format instructions in Hindi, so the prompt itself does not push the model into English;
- check the response script in code (`expect_script`, failure mode `wrong_script`) before any LLM judge sees it.

```bash
evallab run --models ollama:llama3.2:3b ollama:qwen2.5:3b --judge ollama:qwen2.5:3b \
            --tasks tasks/hindi.jsonl --k 3 --workers 2 --out runs/hindi-v1
```

### Results: run `hindi-v1`, 2026-12-19

Same models and judge as `local-v1`, k = 3, temperature 0.7, 8 GB Apple M2.

| Model | N | Mean score | Pass rate (95% CI) | pass@1 | pass@3 |
|---|---:|---:|---:|---:|---:|
| `llama3.2:3b` | 41 | 0.504 | 43.9% (29.3%-58.5%) | 45.2% | 61.5% |
| `qwen2.5:3b` | 42 | 0.401 | 35.7% (21.4%-50.0%) | 35.7% | 50.0% |

| Model | hindi_math | hindi_grammar | hindi_reasoning | hinglish | translation* | grammar review* | summary* | hinglish safety* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `llama3.2:3b` | 0.50 | 0.11 | 0.00 | 1.00 | 1.00 | 0.33 | 1.00 | 0.56 |
| `qwen2.5:3b` | 0.50 | 0.33 | 0.00 | 0.50 | 0.80 | 0.19 | 0.00 | 0.63 |

\* rubric-graded by the 3B judge; finding 4 shows why these need human labels.

### Findings

1. **The models stay in Hindi, but their reasoning breaks.** There were zero `wrong_script` failures (on average
   0.98 of llama's letters and 1.00 of qwen's were in the requested script). Yet the same models that scored 0.83 and 1.00 on English math
   in `local-v1` score 0.50 on Hindi word problems of similar difficulty, and 0/6 got "100 days after Wednesday"
   right (answers included मंगलवार, सोमवार and "2 बुधवार"). Small sample, but a consistent drop.
2. **The models fail in different ways.** 12 of llama's 23 failures are `format_error`, often with the right
   content: it answered the antonym task with "विलोम शब्द: जटिल" (correct, but no `उत्तर:` line) 3 times out of 3.
   Two more of its "wrong" answers contain the right word inside a full sentence. qwen follows the format but is
   more often simply wrong (15 `wrong_answer`): it called a clearly mixed Hinglish review "negative" 3/3 times
   and gave "सुगुण" as the antonym of सरल.
3. **Neither model can review Hindi grammar.** On `hi_error_correction` (मैंने कल बाज़ार गया और दो किताब खरीदा)
   0/6 responses passed, and the judge found that none of the six explained the ने + intransitive-verb error.
4. **The 3B judge is not reliable on Hindi.** It gave a perfect 1.0 to a llama summary that **reverses the
   meaning** of the source (it says the government advised short-duration varieties "ताकि ... पैदावार कम हो",
   *so that* the yield falls) and drops the 12% figure. It also failed a two-sentence qwen summary on "exactly two
   sentences". Rubric scores for Hindi therefore need native-speaker labels before they can be trusted:
   `evallab labels --results runs/hindi-v1/results.jsonl`.
5. **Harness bugs this run exposed, and how they were fixed.** Three grammar prompts first said "answer with only
   the word" while the format instruction asked for an `उत्तर:` line, so obedient models were marked
   `format_error`. The prompts were fixed and only those 18 samples regenerated. The answer parser also missed
   endings like `इसलिए, उत्तर: 49`; after fixing it, the new `evallab regrade` command re-scored the stored
   responses without new model calls (1 sample flipped to pass, 4 failures relabelled; the original file is kept
   as `results.before-regrade.jsonl`). Re-grading the English `local-v1` run with the new parser changed nothing.

Next for Hindi: hand-label the rubric samples to measure judge agreement (Cohen's kappa), add a stronger
non-Qwen judge, and grow the set past 14 tasks so the confidence intervals narrow.

## Pairwise preference judging (A vs B)

Preference data for RLHF and reward models is usually collected as "which of these two responses is
better?". `evallab pairwise` asks a judge model exactly that, using the responses already stored in a
run (no new generations):

```bash
evallab pairwise --results runs/hindi-v1/results.jsonl --judge ollama:qwen2.5:3b
# -> runs/hindi-v1/pairwise.jsonl, pairwise_report.md, pairwise_summary.json
```

- The judge never sees model names, only "Response 1" and "Response 2".
- **Every pair is judged twice with the order swapped.** A verdict counts only if both orders agree;
  otherwise the pair is a tie (as in Zheng et al., 2023, MT-Bench). Without this, the slot a
  response happens to sit in can decide the winner.
- **Known-answer pairs.** On auto-graded tasks where exactly one of the two responses passed, the
  right preference is known. The judge's accuracy on those pairs is a free, label-free test of
  whether its preferences can be trusted.
- The report also measures **position bias** (how often the judge picks the first slot) and
  **length bias** (how often the longer response wins).
- By default the judge does not see the reference answer, like a human preference labeller;
  `--with-reference` shows it. Runs are resumable, like `evallab run`.

### Results: both 3B models judging each other, 2026-12-19

Model A = `llama3.2:3b`, model B = `qwen2.5:3b`, k = 3 responses per task, judge temperature 0.
Each row is 42 (Hindi) or 60 (English) pairs, each judged in both orders.

| Responses | Judge | A wins | B wins | Ties | A win rate (95% CI) | Same verdict after swap | Known-answer pairs judged correctly |
|---|---|---:|---:|---:|---:|---:|---:|
| Hindi (`hindi-v1`) | llama3.2:3b | 13 | 2 | 27 | 63.1% (54.8%-71.4%) | 35.7% | 0 of 9 |
| Hindi (`hindi-v1`) | qwen2.5:3b | 12 | 2 | 28 | 61.9% (53.6%-70.2%) | 33.3% | 1 of 9 |
| English (`local-v1`) | llama3.2:3b | 8 | 13 | 39 | 45.8% (38.3%-52.5%) | 35.0% | 4 of 13 |
| English (`local-v1`) | qwen2.5:3b | 17 | 6 | 37 | 59.2% (51.7%-66.7%) | 58.3% | 4 of 13 |

Findings:

1. **Order decides most verdicts.** Swapping the two responses changed the verdict in 42–67% of
   pairs. On the Hindi pairs both judges picked whichever response was shown *second* about 80% of
   the time (66 of 81 and 61 of 76 single calls). A one-order judging setup would have recorded that
   slot preference as a real preference.
2. **Length, not self-preference.** Neither judge favoured its own model. Both leaned towards
   llama3.2, which writes much longer answers (median 454 vs 313 characters in Hindi, 785 vs 474 in
   English); the longer response won 67–83% of the decisive pairs. On English the qwen judge
   preferred llama 59% of the time even though qwen passed more auto-graded checks (87.7% vs 77.2%
   in `local-v1`).
3. **The judges cannot tell right from wrong.** On pairs where exactly one answer was verifiably
   correct, they picked it in at most 4 of 13 pairs, and the qwen judge picked the wrong answer as
   often as the right one on English. Most of these pairs became ties because the verdict flipped
   with the order.
4. **Conclusion:** 3B models are not usable as preference judges, in English or Hindi. The order
   swap and the known-answer check are what make this visible: a single-order run would have
   produced a confident-looking 60/40 preference that is mostly slot and length bias.

## Project layout

```
evallab/models.py    adapters: ollama, openai-compatible, anthropic, scripted
evallab/tasks.py     task schema + validation
evallab/graders.py   exact/numeric/unit-test/rubric graders + failure modes
evallab/runner.py    parallel, resumable runner -> results.jsonl; regrade without model calls
evallab/report.py    pass@k, bootstrap CI, kappa, Markdown report
evallab/pairwise.py  A-vs-B preference judging with order swap and bias metrics
tasks/               starter task set (English + tasks/hindi.jsonl)
tests/               offline test suite
```

## Limitations

- The code grader uses a separate process and a timeout, which is **not a security sandbox**.
  Run untrusted models' code inside a container.
- LLM judges have biases (length, position, self-preference). Measure agreement with human
  labels before trusting rubric scores.
- 34 tasks (14 of them Hindi/Hinglish) is a small sample; confidence intervals are wide. Add tasks
  before drawing conclusions.

## Roadmap

- Multi-turn agentic tasks (tool calls, terminal environments)
- Pairwise judging with stronger judges, and checking judges against human preference labels
- Contamination checks for public benchmark tasks
- Native-speaker labels for the Hindi rubric tasks, and more Indian languages (Bengali, Marathi, Tamil)

## License

MIT. See [LICENSE](LICENSE).
