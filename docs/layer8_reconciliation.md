# Layer 8: why the draft has three sets of numbers (handoff §5.2)

Written 2026-12-08 for Bart and Tanya. Nothing in the paper or in Table 1's source was changed.

> **Update 2026-12-17: resolved with Tanya's sweep (PR #3).** Table 1 is the sweep's layer 8. The text's values are the sweep's, one layer lower than the text says: the off-by-one of §3 is in the text, not in the sweep, which numbers layers as `hidden_states[L]` like our pipeline. The sweep's layer 8 differs from the main run's because it has its own trials and probes (`outputs/feasibility/layers/tables/layer8_vs_feasibility.csv`). Details: `docs/discrepancies.md` D1 and `scripts/layers/README.md`. The analysis below is kept as written.

## 1. The disagreement

The draft gives two sets of "layer 8" numbers for the same-class past-tense analogies, and our main run gives a third. All are mean ranks (0 = the target is the nearest word).

| Layer 8, mean rank | Our main run, Figure 2 trials (95% CI) | Draft, Table 1 | Draft, text |
|---|---|---|---|
| Word, regular past | 5.1 (2.5 – 8.5) | 4.4 | 1.9 |
| Word, irregular past | 1,480 (968 – 2,046) | 1,338 | 1,520 |
| Wav2Vec, regular past | 7.1 (2.0 – 16.0) | 4.8 | 4.2 |
| Wav2Vec, irregular past | 1,477 (869 – 2,175) | 1,721 | 1,267 |

The text's "layer 9" values equal Table 1's "layer 8" values exactly, in both spaces (Word 1,338; Wav2Vec 1,721).

## 2. Where our numbers come from

- **Runs:** the October 2026 reproduction runs. The Word space is `outputs/analogy/runs/.../experiment_results.csv`, made with the paper's probe (train-clean-100, checkpoint 3200, validation mAP 0.83). The Wav2Vec space is `outputs/analogy/runs_id/.../experiment_results.csv`, made with raw wav2vec2-base layer 8 and no probe. `scripts/feasibility/02_export_compact_data.py` exported both to `outputs/feasibility/data/`, and `scripts/feasibility/build_notebook.py` (Figure 7 cell) wrote the table `outputs/feasibility/tables/table9_regular_vs_irregular.csv`.
- **Trials:** the original authors' `regular` experiment. It samples the source pair and the target pair from the same group: inflection × regular or irregular. We use the past-tense groups only: 1,000 regular → regular trials and 1,000 irregular → irregular trials. **Both spaces use the same 2,000 trials** (checked pair by pair), because trial sampling depends only on the pair lists and the seed, not on the vectors.
- **Exclusions:** we first drop the trials whose source or target base is on the original authors' exclusion list (`common.EXCLUDE_VBD_BASE`: *do, hide, make*, the stress-shift verbs such as *record* and *permit*, plus *dream* and *leap*). That drops 40 regular and 53 irregular trials, leaving 960 and 947. This is why the October numbers have fewer than 1,000 trials.
- **Figure 2 subsets:**
  - Regular: both pairs must be auto-classed regular (`common.auto_class`), which leaves 886 trials over 532 target verbs.
  - Irregular: no modals, no *be*, no homographs, and no base with more than one past, which leaves 716 trials over 95 target verbs.
- **Scoring:**
  - Each trial predicts c + (b − a) from token vectors, with up to 250 token pairings.
  - The trial's rank is that of the best-ranked token of d among all 334,008 tokens, excluding only c's tokens.
  - The mean is taken over trials. The CI resamples target base verbs (2,000 resamples).

## 3. Our layer-8 numbers in full

| Space | Condition | Trials / target verbs | Mean rank (95% CI) | Median | Top-1 |
|---|---|---|---|---|---|
| Word | regular, all | 960 / 563 | 87.3 (5.3 – 248) | 0 | 0.76 |
| Word | regular, Figure 2 | 886 / 532 | 5.1 (2.5 – 8.5) | 0 | 0.77 |
| Word | irregular, all | 947 / 107 | 1,833 (1,133 – 2,712) | 42 | 0.22 |
| Word | irregular, Figure 2 | 716 / 95 | 1,480 (968 – 2,046) | 35 | 0.25 |
| Wav2Vec | regular, all | 960 / 563 | 52.3 (6.0 – 138) | 0 | 0.69 |
| Wav2Vec | regular, Figure 2 | 886 / 532 | 7.1 (2.0 – 16.0) | 0 | 0.71 |
| Wav2Vec | irregular, all | 947 / 107 | 1,672 (995 – 2,436) | 27 | 0.16 |
| Wav2Vec | irregular, Figure 2 | 716 / 95 | 1,477 (869 – 2,175) | 19 | 0.19 |

## 4. What this shows

1. **Table 1 and the text do not come from our main run.**
   - I tried every subset of these trials: all 1,000, without the excluded bases, and the Figure 2 subsets. None reproduces either set of numbers.
   - So Table 1 must come from the sweep run, which drew its own trials and trained one probe per layer.
2. **A different probe cannot explain the Wav2Vec space.**
   - That space has no probe. Its layer-8 numbers can differ between the sweep and our run only through three things:
     - the trial sample;
     - the layer index (which hidden state is called "layer 8");
     - the scoring: what is excluded, ranks over tokens or over types, and 3CosAdd or 3CosMul.
3. **The irregular mean ranks are unstable, and the gaps there are within sampling error.**
   - A few trials whose target lands thousands of words away dominate the mean. The medians are only 19–42.
   - Our 95% CIs contain all four irregular values in the draft: Word 1,338 and 1,520, Wav2Vec 1,721 and 1,267.
   - So these gaps can come from drawing a different set of trials alone. No error is needed to explain them.
4. **One regular value is outside our CI.**
   - Word: Table 1's 4.4 is inside our CI (2.5 – 8.5), but the text's 1.9 is not.
   - Wav2Vec: both 4.8 and 4.2 are inside (2.0 – 16.0).
5. **The text and Table 1 disagree with each other by exactly one layer.**
   - This is inside the sweep material, and our run cannot settle it. It fits an off-by-one between the code behind the figure and text and the code behind the table.
   - Things to check in Tanya's code:
     - Did she index layers as Hugging Face `hidden_states[k]`, or as `encoder.layers[k]` (which numbers the blocks from 0)?
     - Do the figure and the table read the same per-layer file?
6. **Unfiltered regular means are outliers.** Without the Figure 2 filter, the regular mean rank is 87 (Word) and 52 (Wav2Vec), against 5.1 and 7.1 with it. A handful of mislabelled pairs cause that, so the paper should quote the filtered numbers, as Figure 2 does.

## 5. Our layer convention

- `conf/base_model/w2v2_8.yaml` sets `layer: 8`.
- `scripts/extract_hidden_states.py:130` stores `output.hidden_states[layer]` from Hugging Face, where index 0 is the feature projection before the Transformer.
- So our "layer 8" is the output of Transformer block 8, counting blocks from 1. The original authors' code uses the same convention.
- A sweep that hooks `model.encoder.layers[i]` and calls that layer *i* would call our layer 8 "layer 7", and its "layer 8" would be our 9.

## 6. Recommendation for the paper

- **Take every layer-8 number in the text from one run.** Two honest ways:
  - **(a)** Quote the main run (Figure 2's trials) wherever the text says "layer 8": Word 5.1 and 1,480; Wav2Vec 7.1 and 1,477. Use the sweep (Figure 1, Table 1) for the trend across layers only. Say in the caption that the sweep drew its own trials and trained one probe per layer, so its layer-8 values differ from Figure 2's within sampling error.
  - **(b)** Keep the sweep's values in the text, but only after the one-layer shift between the text and Table 1 is resolved, and say they come from the sweep.
- **Show medians or top-1 next to mean ranks, or at least the CIs.** The irregular means move by hundreds between trial samples.
- **Questions for Tanya:**
  1. How are layers indexed?
  2. Which seed, trial counts and filters did the sweep use?
  3. Which per-layer file produced Figure 1 and Table 1?

  Then run the comparison below.

## 7. Comparing the sweep with our run

`scripts/layers/compare_with_main_run.py` reads the sweep's per-layer table in long format: layer, space, condition, mean rank, and optionally top-1. Column names can be mapped with `--col`. For each space and condition, it prints:

- the sweep's layers 7, 8 and 9 next to our layer 8 and its CI;
- the draft's values;
- a flag: "OFF-BY-ONE?" when the sweep's layer 9 matches our layer 8 and its layer 8 lies outside our CI.

`--self-test` runs it on two synthetic sweeps, one aligned with ours and one shifted by a layer, and checks the flags. That test passed on 2026-12-08.

```
python scripts/layers/compare_with_main_run.py <sweep.csv> --col layer=Layer --col mean_rank="Mean rank"
python scripts/layers/compare_with_main_run.py --self-test
```
