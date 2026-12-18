# Pairwise comparison report

## `ollama:llama3.2:3b` (A) vs `ollama:qwen2.5:3b` (B), judged by `ollama:llama3.2:3b`

| Pairs | A wins | B wins | Ties | A win rate (95% CI) | Position-consistent |
|---:|---:|---:|---:|---:|---:|
| 42 | 13 | 2 | 27 | 63.1% (54.8%-71.4%) | 35.7% |

A win rate counts a tie as half a win; 50% means no preference. A pair is a tie when the judge's verdict changed after swapping the order of the two responses.

**Judge biases**

- Picked the response shown first in 18.5% of decisive calls (50% = no position bias).
- The longer response won 80.0% of 15 decisive pairs.
- On 9 auto-graded pairs where exactly one response was correct, the judge picked the correct one 0 times, the wrong one 2 times, and tied 7 times (0.0% accuracy).

| Category | A win rate |
|---|---:|
| hindi_grammar | 66.7% |
| hindi_grammar_review | 50.0% |
| hindi_math | 62.5% |
| hindi_reasoning | 50.0% |
| hindi_summary | 83.3% |
| hindi_translation | 100.0% |
| hinglish | 33.3% |
| hinglish_safety | 83.3% |

## `ollama:llama3.2:3b` (A) vs `ollama:qwen2.5:3b` (B), judged by `ollama:qwen2.5:3b`

| Pairs | A wins | B wins | Ties | A win rate (95% CI) | Position-consistent |
|---:|---:|---:|---:|---:|---:|
| 42 | 12 | 2 | 28 | 61.9% (53.6%-70.2%) | 33.3% |

A win rate counts a tie as half a win; 50% means no preference. A pair is a tie when the judge's verdict changed after swapping the order of the two responses.

**Judge biases**

- Picked the response shown first in 19.7% of decisive calls (50% = no position bias).
- The longer response won 71.4% of 14 decisive pairs.
- On 9 auto-graded pairs where exactly one response was correct, the judge picked the correct one 1 times, the wrong one 0 times, and tied 8 times (11.1% accuracy).

| Category | A win rate |
|---|---:|
| hindi_grammar | 44.4% |
| hindi_grammar_review | 50.0% |
| hindi_math | 70.8% |
| hindi_reasoning | 66.7% |
| hindi_summary | 100.0% |
| hindi_translation | 83.3% |
| hinglish | 41.7% |
| hinglish_safety | 66.7% |
