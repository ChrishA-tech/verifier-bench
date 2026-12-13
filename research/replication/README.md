# Does the same grader fail differently across models?

13 December 2026 · [Paired results and Wilson intervals](scores.md) · [Qwen2.5 7B](../qwen/responses.jsonl) · [Qwen2.5 1.5B](qwen15.jsonl) · [Llama 3.2 1B](llama1.jsonl)

Qwen 7B led overall with 24/39. Llama passed 21/39 and Qwen 1.5B passed 18/39. Qwen 7B and Llama differed by only three passes in aggregate, yet **17 of 39 tasks had different verdicts**. Qwen alone passed ten of those, Llama alone seven.

## Does the review workload transfer?

The original rule escalates any math reply that contains more than a single plain number or fraction. It flagged **2/20 for each Qwen model and 19/20 for Llama**. A review budget calibrated on Qwen would cover just two of those 19 Llama flags. This measures workload, not reviewer accuracy. Many Llama responses included explanations despite the short-answer instruction.

Llama led on math with 11/20, followed by Qwen 7B with 6/20 and Qwen 1.5B with 5/20. The verifier labelled every math failure a wrong answer. Two Llama replies show why that label needs scrutiny.

| Task | Llama conclusion | Extracted | Expected |
|---|---|---:|---:|
| m14 | 47 integers from 1 to 100 divisible by 3 or 5 | 5 | 47 |
| m20 | 15 primes below 50 | 50 | 15 |

The extractor took the last number in the question restatement. Both conclusions were mathematically correct and violated the requested output format. Crediting just these two conclusions would change Llama math to 13/20. Qwen 7B also lost a correct fraction to [LaTeX extraction](../qwen/). All headline counts retain the original grader. These examples are post hoc diagnostics without independent adjudication.

## What happened on Python tasks?

Qwen 7B passed 18/19, Qwen 1.5B passed 13/19 and Llama 1B passed 10/19 under the original rules. The ordering hides three different failure patterns.

- Qwen 7B failed only `word_freq_top`. Its use of `most_common` breaks alphabetical ties. Qwen 1.5B explicitly sorted on negative count and word and passed.
- Qwen 1.5B recorded three wrong answers and three runtime errors. Its `gcd_list` and `binary_search` call math and bisect without imports. Its `flatten` only removes one level of nesting.
- Llama recorded four wrong answers and five runtime errors. All five runtime-labelled responses printed examples. The verifier compares the entire stdout stream with one verdict string. Extra output therefore masks the test outcome.

### Inspecting the five Llama runtime labels

I replayed those exact extracted snippets with the original Python runner and inspected stdout. The following are diagnostic observations, not changes to the benchmark. Treating the last line of arbitrary candidate output as a trusted verdict would be unsafe.

| Task | Runner output after example text | Interpretation |
|---|---|---|
| merge_intervals | ERROR | Exception during testing |
| anagram_groups | FAIL | Wrong result |
| transpose | FAIL | Wrong result |
| pascal_row | FAIL | Wrong result |
| flatten | PASS | All tests passed despite the runtime label |

The `flatten` example prints `[1, 2, 3, 4, 5, 6]` before the runner prints PASS. Counting that one response by functional correctness would move Llama from 10 to 11 of 19. A follow-up verifier should separate candidate output from grading status and regression-test all three cases. The current code tests are finite and passing them does not prove general correctness.

## Protocol

I reused the published 7B run and generated one fresh response per task for each smaller model. Base commit f82bd31. All three runs used Ollama 0.5.7 locally on CPU, temperature 0, seed 0, context 2048 and the same user prompts. The harness used each model's packaged chat template. Generation used `vbench.model_eval.ollama`, checkpointed each response, then replayed the saved answers through `vbench.model_eval.run` after inspecting the Python. Latencies measure generation requests. No answer repairs or best-of-N selection.

| Ollama tag | Quantisation | Verified model layer SHA-256 |
|---|---|---|
| qwen2.5:7b | Q4_K_M | 2bada8a7450677000f678be90653b85d364de7db25eb5ea54136ada5f3933730 |
| qwen2.5:1.5b | Q4_K_M | 183715c435899236895da3869489cc30ac241476b4971a20285b1a462818a5b4 |
| llama3.2:1b | Q8_0 | 74701a8c35f6c8d9a4b91f3f3497643001d63e0c7a84e085bed452548fa88d45 |

These are 39 paired tasks, not 117 independent questions. The descriptive 95% Wilson intervals use z = 1.96. The tasks are small and hand-selected. The results cannot isolate model size from training, quantisation or template effects. The sensitivity rows omit `to_roman` because of its known standard-library overlap.

## Recompute from stored verdicts

From the repository root, run these commands without invoking a model or executing generated Python.

```sh
python -m research.replication.compare
python -m vbench.audit research/replication/qwen15.jsonl
python -m vbench.audit research/replication/llama1.jsonl
```

For fresh runs follow the [original isolation guidance](../qwen/README.md#reproduce) with the two model tags above and distinct output files. The harness executes untrusted Python and needs a disposable environment with no credentials.
