# LLM Evaluation Report

## Overall

| Model | N | Mean score | Pass rate (95% CI) | pass@1 | pass@3 |
|---|---:|---:|---:|---:|---:|
| `ollama:qwen2.5:3b` | 57 | 0.916 | 87.7% (78.9%-94.7%) | 87.7% | 94.7% |
| `ollama:llama3.2:3b` | 57 | 0.779 | 77.2% (66.7%-87.7%) | 77.2% | 89.5% |

## Mean score by category

| Model | code_review | coding | explanation | grounding | logic | math |
|---|---:|---:|---:|---:|---:|---:|
| `ollama:llama3.2:3b` | 1.00 | 0.92 | 1.00 | 1.00 | 0.11 | 0.83 |
| `ollama:qwen2.5:3b` | 0.90 | 0.93 | 1.00 | 1.00 | 0.67 | 1.00 |

## Failure modes (count of failed samples)

| Model | format_error | partial | syntax_error | wrong_answer |
|---|---:|---:|---:|---:|
| `ollama:llama3.2:3b` | 1 | 1 | 1 | 10 |
| `ollama:qwen2.5:3b` | 0 | 4 | 0 | 3 |

Legend: **format_error**: answer/code not in the requested format; **partial**: some unit tests or rubric criteria met, not all; **syntax_error**: code does not parse; **wrong_answer**: ran/answered but was incorrect

## Hardest tasks (lowest pass rate across all models)

- `logic_letter_count`: 0.0%
- `logic_days`: 50.0%
- `code_lru_cache`: 66.7%
- `math_bat_ball`: 66.7%
- `logic_odd_one_out`: 66.7%

## Excluded from scores

- judge_error: 6 (judge output could not be parsed (excluded from scores))
