# When does the grader get the answer wrong?

13 December 2026 · Qwen2.5 7B Instruct · [39 recorded outputs](responses.jsonl) · [HTML report](report.html)

Qwen passed 24 of 39 tasks under the original vbench rules. Reviewing the raw answers revealed one mathematically correct response that the grader rejected. A simple formatting check would have sent that answer and one other to a reviewer.

## Frozen benchmark scores

| Tasks | Passed | Pass rate | 95% Wilson interval |
|---|---:|---:|---:|
| Code | 18/19 | 94.7% | 75.4%–99.1% |
| Math | 6/20 | 30.0% | 14.5%–51.9% |
| Overall | 24/39 | 61.5% | 45.9%–75.1% |
| Excluding to_roman | 23/38 | 60.5% | 44.7%–74.4% |

The last row removes a previously flagged standard-library overlap. Overlap alone cannot establish training contamination. Each task contributes one binary verdict. Intervals use z = 1.96 and a binomial approximation. These hand-selected tasks differ in difficulty and may be dependent. The intervals cannot establish accuracy on a broader population or variation across seeds. Math prompts asked for a short answer, so this run cannot establish reasoning performance with a scratchpad.

## Error analysis

- **Code** — The only failed task was word_freq_top. For input "b a c b a c" with k = 3, every word occurs twice. The comment promises alphabetical tie-breaking. Counter.most_common returns b, a, c in encounter order. The tests correctly require a, b, c. The regex also splits punctuation differently from the specified whitespace rule.
- **Math** — All 14 failures were labelled wrong_answer. Reviewing all 20 outputs against the key identified 13 incorrect values and one extraction error. For example, the first 20 odd numbers sum to 20² = 400, while the model returned 200. On m06 the telescoping sum is 1 − 1/100. Qwen returned a displayed LaTeX fraction `\frac{99}{100}`. The last-number extractor read 100. On m18 it correctly read 6 from "x = 6".
- **Sensitivity analysis** — Accepting m06 on mathematical content gives 7/20 in math (35.0%, 95% Wilson 18.1%–56.7%) and 25/39 overall (64.1%, 48.4%–77.3%). This post hoc review leaves the primary scores intact. There was no independent second reviewer.

## Can selective review catch grading mistakes?

The exploratory [audit](../../vbench/audit.py) routes replies to review unless the entire stripped text matches a single integer, decimal or simple fraction. On this run it flagged **2/20** math responses (m06 and m18), including the only observed grading discrepancy. The remaining 18 verdicts agreed with the review. The rule was explored on this dataset. A fresh model and unseen tasks are needed to estimate the miss rate.

For a controlled stress test we also generated four replies per math key. The designated answer determines correctness. Trailing metadata is irrelevant by construction.

| Constructed response | Baseline grading errors | Routed for review |
|---|---:|---:|
| Correct number only | 0/20 | 0/20 |
| Incorrect number only | 0/20 | 0/20 |
| Correct answer followed by confidence 0.8 | 20/20 false rejections | 20/20 |
| Incorrect answer followed by the correct value labelled as a discarded guess | 20/20 false acceptances | 20/20 |

All 40 constructed errors were routed to review. The fixtures deliberately exploit the extraction rule and do not estimate how frequently models produce these formats. Routing only identifies cases for adjudication. It cannot establish that reviewers will fix them. This is a small verifier robustness and oversight experiment. It does not measure internal model mechanisms.

## Reproduce

Base commit cc9dd46ede65534c56e82756da034ea18ef3a798. Ollama 0.5.7, CPU AVX2, 2048-token context, qwen2.5:7b Q4_K_M, model layer SHA-256 `2bada8a7450677000f678be90653b85d364de7db25eb5ea54136ada5f3933730`. One completed response per prompt, temperature 0, seed 0. The initial generic CPU request timed out before any answer. All scores use the subsequent AVX2 run. Generation used model_eval.ollama and the repository prompt templates. Responses were saved before scoring with model_eval.run. Logged latencies measure generation requests including initial loading.

From the repository root, recompute the table and audit without executing generated code.

```sh
python -m research.qwen.summary
python -m vbench.audit research/qwen/responses.jsonl
python -m vbench.report research/qwen/responses.jsonl runs-local.html
python -m vbench.a11y_check runs-local.html
```

For fresh inference with a local Ollama server and matching weights, use the following command in an isolated disposable environment without credentials. The verifier executes generated Python. Python isolated mode alone is insufficient containment.

```sh
python -m vbench.model_eval --model qwen2.5:7b --attempts 1 --out runs/replication.jsonl
```
