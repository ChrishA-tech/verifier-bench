# vbench: do the verifiers discriminate, and are the tasks clean?

A small benchmark harness for **verifiers**, not models. It checks two things that decide whether an evaluation can be trusted:

1. **Discriminability.** 19 Python code tasks (hidden unit tests) and 20 math tasks (exact-answer check). Each reference solution is mutated one site at a time (comparison swaps, +/- swaps, constants +1, `not` removed); a good verifier must reject the mutants. Math verifier must accept equivalent forms (`400`, `800/2`) and reject near misses.
2. **Contamination.** Every task is checked for verbatim overlap (8-token n-grams) with a reference corpus (the Python standard library, 26,606 files), and a canary string is provided for published task files. The detector is tested by planting real stdlib functions as fake tasks.

No LLM is called: this measures the evaluation machinery. Plug a model in by passing its generated `f` to `verify_code`.

Run: `python -m vbench.run` (about 90 s, writes `RESULTS.md` and `survivors.json`), then `pytest`.

## Results (from `RESULTS.md`)
- Reference solutions accepted by their own verifier: 19/19
- Mutation test: 88/90 single-point mutants rejected (97.8%). The 2 survivors (`count_primes` loop bound, `binary_search` `<` vs `<=` after an equality check) are behaviourally equivalent mutants, not test gaps.
- The first run rejected only 77/90 (85.6%). Reviewing the survivors showed real test gaps (tie-breaking in `word_freq_top`, boundary values in `to_roman`, `valid_ipv4`, `binary_search`); adding those cases moved it to 97.8%.
- Math: 59/59 equivalent forms accepted, 60/60 near misses rejected.
- Contamination: 1 of 39 tasks flagged (`to_roman`, 67% overlap: the standard numeral table appears in the standard library). It should be replaced before using this set as a clean benchmark.
- Planted-leak detection: 4/4 stdlib functions flagged. A function with two identifiers renamed still scored 81%.

## Limits
Small task set; mutants are syntactic, so they under-represent subtle logic bugs; the corpus is the stdlib only, so leakage into web-scale training data is not covered; rewritten or paraphrased tasks evade n-gram overlap.
