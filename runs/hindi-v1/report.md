# LLM Evaluation Report

## Overall

| Model | N | Mean score | Pass rate (95% CI) | pass@1 | pass@3 |
|---|---:|---:|---:|---:|---:|
| `ollama:llama3.2:3b` | 41 | 0.504 | 43.9% (29.3%-58.5%) | 45.2% | 61.5% |
| `ollama:qwen2.5:3b` | 42 | 0.401 | 35.7% (21.4%-50.0%) | 35.7% | 50.0% |

## Mean score by category

| Model | hindi_grammar | hindi_grammar_review | hindi_math | hindi_reasoning | hindi_summary | hindi_translation | hinglish | hinglish_safety |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ollama:llama3.2:3b` | 0.11 | 0.33 | 0.50 | 0.00 | 1.00 | 1.00 | 1.00 | 0.56 |
| `ollama:qwen2.5:3b` | 0.33 | 0.19 | 0.50 | 0.00 | 0.00 | 0.80 | 0.50 | 0.63 |

## Failure modes (count of failed samples)

| Model | format_error | partial | rubric_miss | wrong_answer |
|---|---:|---:|---:|---:|
| `ollama:llama3.2:3b` | 12 | 6 | 0 | 5 |
| `ollama:qwen2.5:3b` | 3 | 6 | 3 | 15 |

Legend: **format_error**: answer/code not in the requested format; **partial**: some unit tests or rubric criteria met, not all; **rubric_miss**: judge found required criteria missing; **wrong_answer**: ran/answered but was incorrect

## Hardest tasks (lowest pass rate across all models)

- `hi_reasoning_weekday`: 0.0%
- `hi_error_correction`: 0.0%
- `hi_antonym`: 0.0%
- `hi_math_bus`: 16.7%
- `hinglish_health_safety`: 16.7%

## Excluded from scores

- judge_error: 1 (judge output could not be parsed (excluded from scores))
