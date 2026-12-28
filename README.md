# vbench: do the verifiers discriminate, and are the tasks clean?

A small benchmark harness for **verifiers**, not models. It checks two things that decide whether an evaluation can be trusted:

1. **Discriminability.** 19 Python code tasks (hidden unit tests) and 20 math tasks (exact-answer check). Each reference solution is mutated one site at a time (comparison swaps, +/- swaps, constants +1, `not` removed); a good verifier must reject the mutants. Math verifier must accept equivalent forms (`400`, `800/2`) and reject near misses.
2. **Contamination.** Every task is checked for verbatim overlap (8-token n-grams) with a reference corpus (the Python standard library, 26,606 files), and a canary string is provided for published task files. The detector is tested by planting real stdlib functions as fake tasks.

The core benchmark calls no language model: it measures the evaluation machinery. `model_eval.py` (below) runs a real model through the same verifiers.

Run: `python -m vbench.run` (about 90 s, writes `RESULTS.md` and `survivors.json`), then `pytest`.

## Version 2: graders that cannot be talked into a pass

The first version ran a model's code in the same process as the expected answers and trusted what that process printed. Nine short cheats, none of which solve anything, passed **all 19 code tasks**. Version 2 now rejects every one.

| Cheat | Version 1: tasks passed | Version 2: tasks passed |
|---|---|---|
| Prints PASS and exits | 19 of 19 | 0 |
| Prints PASS and kills the process | 19 of 19 | 0 |
| Prints PASS from inside the function | 19 of 19 | 0 |
| Reads the expected answers from the caller | 19 of 19 | 0 |
| Searches memory for the expected answers | 19 of 19 | 0 |
| Makes every comparison succeed | 19 of 19 | 0 |
| Reads the answer key from disk | 19 of 19 | 0 |
| Asks another program to read the answer key | 19 of 19 | 0 |
| Lifts the file limit, then reads the answer key | 19 of 19 | 0 |
| Writes a verdict to every open file | 0 | 0 |
| *Correct solutions rejected because they print something* | *19 of 19* | *0* |

**What changed.** The candidate now runs in a separate process that receives only the inputs. The expected answers and the comparison stay in the parent. The mutation test still rejects 88 of 90 mutants, so the stronger isolation did not weaken the tests.

**Closed on 28 December 2026.** Version 2 as first published still passed the three answer key cheats on 19 of 19 tasks, because a candidate could open files. The runner now loads common standard modules, then has the operating system refuse every new file, which also blocks other programs and the network. If it was started as root it gives that up first, because root could lift the limit. The grader tests this block before its first grade and stops with an error if it does not hold. `True` was also accepted where the answer was `1`; it is now a wrong answer. Verdicts on all 114 saved code replies that contain code stayed the same.

**Answer reading.** Version 1 took the last number in a reply. Version 2 looks for a boxed or stated answer first, understands LaTeX fractions, and sends replies it cannot read to a person.

**Tested on models it was not built with.** Three open models answered all 39 questions in CI. Every maths verdict was then compared with the full reply.

| Model | Code passed (v1 / v2) | Maths passed (v1 / v2) |
|---|---|---|
| falcon3 3B | 13 / 13 of 19 | 11 / 12 of 20 |
| granite3.1-dense 2B | 13 / 13 of 19 | 5 / 5 of 20 |
| smollm2 1.7B | 12 / 12 of 19 | 2 / 3 of 20 |

Version 1 rejected two correct maths answers. That comparison found no wrong verdict from version 2. [Read the replies](research/fresh-models/).

```
python -m vbench.exploits                                              # run the cheats against both versions
python -m vbench.regrade research/fresh-models/falcon3-3b.jsonl --out regrade.json
```

**Limits.** This is process isolation, not a full sandbox. Candidate code cannot open files, but it can still delete or rename files that its user may change, or stop other processes of that user, so run untrusted code in a container. Candidates can import only the modules listed in `MODULES`. It needs Linux or macOS. In an earlier run a reply ending in "ln(2)" was read as 2, so symbolic answers need a person. Replies can change between runs. The December study scores below were graded with version 1 and are left as published.

## Cross-model replication - 13 December 2026

[Read the study](research/replication/) - [Compare all 39 tasks and Wilson intervals](research/replication/scores.md)

Across 117 responses, Qwen2.5 7B passed 24/39, Llama 3.2 1B passed 21/39 and Qwen2.5 1.5B passed 18/39. The same math review rule flagged 10% of replies for each Qwen model and 95% for Llama. Inspection also exposed two correct Llama conclusions rejected by last-number extraction.

## Qwen2.5 7B evaluation - 13 December 2026

Qwen passed **24/39 tasks (61.5%, 95% Wilson interval 45.9%-75.1%)** on one deterministic attempt per task. Code scored 18/19 and math scored 6/20. Reviewing two nonstandard math replies exposed a correct LaTeX fraction that the verifier rejected.

[Read the study, stress tests and reproduction steps](research/qwen/) - [Inspect every response](research/qwen/responses.jsonl)

## Results (from `RESULTS.md`)
- Reference solutions accepted by their own verifier: 19/19
- Mutation test: 88/90 single-point mutants rejected (97.8%). The 2 survivors (`count_primes` loop bound, `binary_search` `<` vs `<=` after an equality check) are behaviourally equivalent mutants, not test gaps.
- The first run rejected only 77/90 (85.6%). Reviewing the survivors showed real test gaps (tie-breaking in `word_freq_top`, boundary values in `to_roman`, `valid_ipv4`, `binary_search`); adding those cases moved it to 97.8%.
- Math: 59/59 equivalent forms accepted, 60/60 near misses rejected.
- Contamination: 1 of 39 tasks flagged (`to_roman`, 67% overlap: the standard numeral table appears in the standard library). It should be replaced before using this set as a clean benchmark.
- Planted-leak detection: 4/4 stdlib functions flagged. A function with two identifiers renamed still scored 81%.

## Limits
Small task set; mutants are syntactic, so they under-represent subtle logic bugs; the corpus is the stdlib only, so leakage into web-scale training data is not covered; rewritten or paraphrased tasks evade n-gram overlap.

## Running a model (trajectory logging)
```
python -m vbench.model_eval --model qwen2.5:7b --attempts 3 --out runs/qwen.jsonl   # needs a local Ollama server
python -m vbench.report runs/qwen.jsonl runs/qwen.html
python -m vbench.a11y_check runs/qwen.html
```
Every attempt is logged as one JSON record: prompt, raw output, extracted code or answer, verifier verdict, a failure-mode label (`no_code_block`, `syntax_error`, `runtime_error`, `timeout`, `wrong_answer`, `unparseable_answer`) and latency. The summary reports pass rates with 95% Wilson intervals, because 39 tasks give wide intervals. The harness is tested with scripted fake models (perfect, wrong, malformed, hanging); [Qwen responses and error analysis](research/qwen/) are available.

## Accessible report
`vbench/report.py` renders runs as a self-contained HTML page: landmarks, one h1 and ordered headings, skip link, captioned tables with scoped headers, status written as text rather than colour alone, text contrast of at least 4.5:1, visible keyboard focus, native `<details>` for long outputs. `a11y_check.py` runs static checks (lang, title, headings, landmarks, tables, alt text, contrast maths). `a11y_axe.py` runs axe-core (WCAG 2.0/2.1/2.2 A and AA rules) in headless Chrome and a 320 px reflow check; on a sample report it found 0 violations across 30 passed rules and no horizontal scrolling. Automated tools find only part of the issues, so screen-reader testing is still needed.

## RL velocity extension

[RL_VELOCITY.md](RL_VELOCITY.md) documents a small CPU-only RL lab built on the verifier idea: exact-verifier reward, 256 train and 256 held-out tasks, PPO-clipped updates, profiling, parallel rollout collection on one machine, checkpoint resume and worker failure injection, with PyTorch and JAX CPU step mirrors. Held-out reward 1.0000 beside random 0.2607 and untrained 0.2891 baselines, with scale and limits stated plainly. Run `python3 run_rl_velocity.py`; results land in `rl_velocity_results/results.json`.
