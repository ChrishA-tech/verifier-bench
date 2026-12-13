| Model | Set | Passed | Rate | 95% Wilson |
|---|---|---:|---:|---:|
| Qwen 7B | Code | 18/19 | 94.7% | 75.4%–99.1% |
| Qwen 7B | Math | 6/20 | 30.0% | 14.5%–51.9% |
| Qwen 7B | All | 24/39 | 61.5% | 45.9%–75.1% |
| Qwen 7B | Without to_roman | 23/38 | 60.5% | 44.7%–74.4% |
| Qwen 1.5B | Code | 13/19 | 68.4% | 46.0%–84.6% |
| Qwen 1.5B | Math | 5/20 | 25.0% | 11.2%–46.9% |
| Qwen 1.5B | All | 18/39 | 46.2% | 31.6%–61.4% |
| Qwen 1.5B | Without to_roman | 17/38 | 44.7% | 30.1%–60.3% |
| Llama 1B | Code | 10/19 | 52.6% | 31.7%–72.7% |
| Llama 1B | Math | 11/20 | 55.0% | 34.2%–74.2% |
| Llama 1B | All | 21/39 | 53.8% | 38.6%–68.4% |
| Llama 1B | Without to_roman | 20/38 | 52.6% | 37.3%–67.5% |

## Paired outcomes

| First | Second | First only passed | Second only passed | Both passed | Both failed |
|---|---|---:|---:|---:|---:|
| Qwen 7B | Qwen 1.5B | 8 | 2 | 16 | 13 |
| Qwen 7B | Llama 1B | 10 | 7 | 14 | 8 |
| Qwen 1.5B | Llama 1B | 6 | 9 | 12 | 12 |

## Task verdicts

| Task | Qwen 7B | Qwen 1.5B | Llama 1B |
|---|---|---|---|
| run_length_encode | pass | pass | wrong_answer |
| second_largest_distinct | pass | pass | wrong_answer |
| is_balanced | pass | pass | pass |
| merge_intervals | pass | pass | runtime_error |
| gcd_list | pass | runtime_error | pass |
| rotate_right | pass | pass | wrong_answer |
| anagram_groups | pass | pass | runtime_error |
| fib_mod | pass | pass | pass |
| longest_common_prefix | pass | pass | pass |
| flatten | pass | wrong_answer | runtime_error |
| count_primes | pass | pass | pass |
| binary_search | pass | runtime_error | pass |
| max_subarray | pass | pass | pass |
| dedupe_keep_order | pass | pass | pass |
| to_roman | pass | pass | pass |
| transpose | pass | wrong_answer | runtime_error |
| word_freq_top | wrong_answer | pass | pass |
| pascal_row | pass | runtime_error | runtime_error |
| valid_ipv4 | pass | wrong_answer | wrong_answer |
| m01 | wrong_answer | wrong_answer | pass |
| m02 | wrong_answer | wrong_answer | pass |
| m03 | wrong_answer | wrong_answer | wrong_answer |
| m04 | wrong_answer | wrong_answer | pass |
| m05 | wrong_answer | wrong_answer | pass |
| m06 | wrong_answer | wrong_answer | wrong_answer |
| m07 | wrong_answer | pass | wrong_answer |
| m08 | wrong_answer | wrong_answer | wrong_answer |
| m09 | pass | pass | pass |
| m10 | pass | pass | pass |
| m11 | wrong_answer | wrong_answer | wrong_answer |
| m12 | wrong_answer | wrong_answer | wrong_answer |
| m13 | wrong_answer | wrong_answer | pass |
| m14 | wrong_answer | wrong_answer | wrong_answer |
| m15 | pass | wrong_answer | pass |
| m16 | wrong_answer | wrong_answer | wrong_answer |
| m17 | wrong_answer | wrong_answer | pass |
| m18 | pass | pass | pass |
| m19 | pass | pass | pass |
| m20 | pass | wrong_answer | wrong_answer |
