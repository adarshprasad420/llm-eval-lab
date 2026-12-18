# Pairwise comparison report

## `ollama:llama3.2:3b` (A) vs `ollama:qwen2.5:3b` (B), judged by `ollama:llama3.2:3b`

| Pairs | A wins | B wins | Ties | A win rate (95% CI) | Position-consistent |
|---:|---:|---:|---:|---:|---:|
| 60 | 8 | 13 | 39 | 45.8% (38.3%-52.5%) | 35.0% |

A win rate counts a tie as half a win; 50% means no preference. A pair is a tie when the judge's verdict changed after swapping the order of the two responses.

**Judge biases**

- Picked the response shown first in 44.7% of decisive calls (50% = no position bias).
- The longer response won 66.7% of 21 decisive pairs.
- On 13 auto-graded pairs where exactly one response was correct, the judge picked the correct one 4 times, the wrong one 1 times, and tied 8 times (30.8% accuracy).

| Category | A win rate |
|---|---:|
| code_review | 100.0% |
| coding | 54.8% |
| eval_design | 33.3% |
| explanation | 66.7% |
| grounding | 50.0% |
| logic | 33.3% |
| math | 30.6% |

## `ollama:llama3.2:3b` (A) vs `ollama:qwen2.5:3b` (B), judged by `ollama:qwen2.5:3b`

| Pairs | A wins | B wins | Ties | A win rate (95% CI) | Position-consistent |
|---:|---:|---:|---:|---:|---:|
| 60 | 17 | 6 | 37 | 59.2% (51.7%-66.7%) | 58.3% |

A win rate counts a tie as half a win; 50% means no preference. A pair is a tie when the judge's verdict changed after swapping the order of the two responses.

**Judge biases**

- Picked the response shown first in 35.3% of decisive calls (50% = no position bias).
- The longer response won 82.6% of 23 decisive pairs.
- On 13 auto-graded pairs where exactly one response was correct, the judge picked the correct one 4 times, the wrong one 4 times, and tied 5 times (30.8% accuracy).

| Category | A win rate |
|---|---:|
| code_review | 83.3% |
| coding | 73.8% |
| eval_design | 66.7% |
| explanation | 50.0% |
| grounding | 50.0% |
| logic | 38.9% |
| math | 50.0% |
