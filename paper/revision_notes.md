# Revision notes for the final paper

For Bart and Tanya. Each section gives the numbers with their source and a suggested sentence or two. The paper's LaTeX is not edited here. Sections follow `final_paper_claude_code_handoff.md` §5. Added 2026-12-08.

## 5.1 Can a regularization be retrieved at all? (Reviewer 1)

**Source:**
- Tables: `outputs/final/tables/t8_vocab_availability.csv` (one row per verb) and `t8_vocab_availability_summary.csv`.
- Script: `scripts/past_tense/08_vocab_availability.py`.
- Inputs: the midpoint trials. No analogy was rerun.
- Check: the script reproduces `t4_overreg_proxy.csv` exactly in all 12 cells they share, including the paper's 6% and 66%.

**What was checked.** Analogy predictions are retrieved from the 32,046 word types spoken in train-clean-100, so *ringed* can only be predicted if someone said it. For every irregular target verb, the script checks whether a word type exists whose most common pronunciation is the base plus [t], [d] or [ɪd]. It also checks spelled regularizations (base+ed, +d, +'d, a doubled consonant + ed, y → ied). The true past and its homophones never count.

**Word space, regular → vowel change (the paper's 6%):**

| | Value |
|---|---|
| Misses that are base + [t]/[d]/[ɪd] (the paper's 6%) | 6.1% [2.5, 10.3] of 859 misses |
| Targets with any word pronounced base + [t]/[d]/[ɪd] | **19 of 71** (27%) |
| … with the allomorph phonology predicts | 15 of 71 (21%) |
| … spelled as a regularization | 12 of 71 (17%) |
| Misses landing on that form, verbs where one exists | **21.3% [11.3, 33.0]** of 244 misses |
| Same verbs, random source pair (floor) | 0.0% of 277 misses |
| Misses ending in [t]/[d], verbs where a regularization exists | 72% [59, 84] |
| Misses ending in [t]/[d], verbs where none exists | 64% [55, 73] |
| Misses ending in [t]/[d], all verbs (the paper's 66%) | 66.1% [58.4, 73.5] |

Wav2Vec space, same experiment: 1.9% overall, and 6.5% [1.1, 13.6] for the verbs where a form exists. 23% and 24% of misses end in [t]/[d], with and without a form.

**Things to know before writing it up:**
- **The forms that exist are rare.** Token counts in the analogy set: *comed* 1, *throwed* 1, *ringed* 1, *speeded* 1, *slided* 1, *dived* 2, *crowed* 3, *waked* 5, *knowed* 5.
- **Many sound-alikes are unrelated words.** Examples: *seat* (see), *note* (know), *throat* (throw), *wind* (win), *fault* (fall), *flight* (fly), *beat* (be).
- **What the 52 base + t/d misses are.** 43 are spelled regularizations: *crowed* 13, *seed* 7, *comed* 6, *dived* 4, *speeded* 4, *ringed* 3, *throwed* 3, *waked* 3. The other 9 are *bared* 6 and *wind* 3. *Seed* (see + d) is spelled and pronounced like a regularization, but it is a different word.
- **Do not cite the Wav2Vec suppletive cell of `t4` as regularization.** Its 21.6% is entirely *beat* for *be*. See `docs/discrepancies.md` D2.
- **Over all four irregular classes (Word):** 29 of 98 targets (30%) have a form. For those verbs, 9.9% [3.6, 27.5] of misses land on it. *build → builded* gives 66 of the 95 misses for devoicing.
- **The rate for verbs without a form is 0 by construction**, so it is not reported as a finding.

**Suggested text:** "Because predictions are retrieved from the words spoken in the corpus, a regularized past can only be produced if it occurs there. For only 19 of the 71 vowel-change verbs does any word sound like the base plus [t], [d] or [ɪd] (*crowed*, *comed*, *throwed*, but also unrelated words such as *seat* for *see*). For those verbs, 21% [11, 33] of the regular step's misses landed on that form, against 0% from a random source pair, and against 6% over all verbs. The pull towards a final [t]/[d] does not depend on such a form existing: 72% of misses ended in [t]/[d] when one existed, and 64% when none did."

## 5.2 Layer 8: three sets of numbers (both reviewers)

See `docs/layer8_reconciliation.md` (full analysis) and `docs/discrepancies.md` D1.

**In short:**
- Table 1 and the text do not come from our main run. The irregular gaps are within our 95% CIs. The text's Word regular 1.9 is not.
- The text and Table 1 differ from each other by exactly one layer, so Tanya's layer indexing needs checking.

**Recommendation:**
- Quote every layer-8 number in the text from one run. The Figure 2 run gives Word 5.1 and 1,480, and Wav2Vec 7.1 and 1,477.
- Say that the sweep (Figure 1, Table 1) drew its own trials and trained one probe per layer.
- Show medians or CIs next to the irregular mean ranks.

## 5.3 How one trial is built (Reviewer 2: "up to 250 token-level instances")

**Source:**
- `src/analysis/analogy.py:261-381` (`iter_equivalences`, `run_experiment_equiv_level`).
- `notebooks/analogy/prepare_inputs.ipynb`, cells 3, 11 and 27.
- `notebooks/past_tense/run_past_tense.ipynb`.
- `scripts/past_tense/03_summarize.py`.

**Facts from the code:**
- **Candidate set.** Each word type is represented by at most 100 of its tokens (`subsample_instances(100)`). That gives 334,008 tokens of 32,046 types, and all of them are retrieval candidates.
  - Pairs used in conditions need both words to have **more than 5** tokens (`labels > min_samples_per_word`, so at least 6). Check the paper's wording; "at least five" would be off by one.
- **Token pairings.** For each (base, past) pair, every base token is paired with every past token, so there are up to 100 × 100 pairings.
- **Trials.**
  - A trial is one source pair (a : b) and one different target pair (c : d) from the condition.
  - Up to 1,000 trials are drawn without replacement from all such combinations.
  - numpy's seed is set to 42 once per condition, so both spaces see the same trials.
- **Token pairings per trial.**
  - n = min(250, the larger of the two pairs' numbers of token pairings).
  - Each side is resampled to n pairings: with replacement if it has fewer, without if it has more.
  - So "up to 250" counts token **pairings**, not tokens.
- **Prediction.**
  - For k = 1…n, the prediction is c_k + (b_k − a_k), normalised to unit length. Here a_k and b_k are the base and past tokens of the k-th source pairing, and c_k is the base token of the k-th target pairing.
  - The cosine distance from each prediction to every candidate token is computed, and **the distances are averaged over the n predictions. The vectors are not averaged.**
- **Excluded.** Only the tokens of c, the target's base word, are excluded. The tokens of a and b stay candidates. (Nigel's type-level analysis excludes a, b and c; say so where both appear.)
- **Score.**
  - The rank is that of the best-ranked token of d, the target past, among the candidate tokens, with 0 = nearest. Ranks are over tokens, not word types.
  - Exact ties are broken by sort order; the code does not average tied ranks.
- **Homophones.**
  - Scored strictly: a homophone of d (*new* for *knew*) ranked first is an error.
  - A lenient top-1 that accepts homophones is computed afterwards (`03_summarize.py`). It changes top-1 by at most 0.8 points over all past-tense experiments (0.008, Word devoicing → regular), and by at most 0.4 points in the Figure 3 cells.
- **Why some conditions have fewer than 1,000 trials:**
  1. Some conditions have fewer than 1,000 distinct combinations: semi-regular → semi-regular has 19 × 18 = 342.
  2. Figure 2's 886 and 716 are subsets of 1,000 sampled trials. First, the trials whose base is on the original authors' exclusion list are dropped (*do, hide, make*, stress-shift verbs, *dream, leap*): 1,000 → 960 regular and 947 irregular. Then the Figure 2 filters apply: regular pairs auto-classed regular → 886; no modals, *be*, homographs or bases with two pasts → 716.

**Suggested text:** "Each trial pairs a source pair (*a* : *b*) with a different target pair (*c* : *d*) of the same condition, drawn without replacement (up to 1,000 per condition, seed 42). Because each word has many spoken tokens, we draw up to 250 token pairings per trial, compute *c* + *b* − *a* for each, and average the cosine distances of these predictions to every token in the vocabulary (334,008 tokens of 32,046 words). The score is the rank of the nearest token of *d*, excluding only the tokens of *c*; a homophone of *d* ranked first counts as an error. Conditions with fewer than 1,000 trials either have fewer possible pairs (19 × 18 = 342 for semi-regular verbs) or were filtered after sampling (Figure 2)."

## 5.4 The word probe (Reviewer 2: exact loss and architecture)

**Source:**
- Config: `conf/model/ffff_32.yaml`, `conf/config.yaml`, `conf/equivalence/word_broad_10frames_fixedlen25.yaml`.
- Code: `src/models/integrator.py` (lines 30-52, 162-189, 342-354, 455-525, 635-654), `src/train.py` (lines 141-172), `src/datasets/speech_equivalence.py` (lines 319-369).
- The trained checkpoint: `outputs/models/librispeech-train-clean-100/w2v2_8/ffff_32/word_broad_10frames_fixedlen25/checkpoint-3200/config.json`.

**Architecture.**
- A single linear map applied to one frame at a time: z = W h + b, with W of size 32 × 768, where h is a frame of wav2vec2-base layer 8.
- `num_layers: 0` replaces the recurrent layer by the identity (`RNNModel`), and the model keeps the last frame of its input window (`compute_embeddings`). That frame is the labelled one, so in effect the probe embeds single frames.
- No regularization.
- For the analogies, a token's vector is the mean of its frames' 32-dimensional embeddings.

**Training data.**
- Every word token of train-clean-100, with word and phone boundaries from the Lugosch alignments.
- Each frame inside a phone gets its word's label, with at most 10 evenly spaced frames per phone.
- Words are kept if they occur in at least as many utterances as the 10th percentile of all words, and in at least 5 utterances. That leaves 11,512 word classes and 13.6 million labelled frames.
- Held out: 10% of the labelled frames, capped at 10,000 frames.

**Pairs.**
- Anchor: a labelled frame.
- Positive: another labelled frame with the same word label, drawn at random. It can come from the same token or from another token of that word.
- Negatives: the other anchors in the same batch of 32 that carry a different word label ("in-batch soft negatives").

**Loss** (`ContrastiveEmbeddingHingeObjective`, `loss_form: hinge`), with m = 0.3759:

$$
\mathcal{L} \;=\; \frac{1}{|P|} \sum_{(i,j)\in P} \max\!\Bigl(0,\; m - \bigl[\cos(z_i, z_i^{+}) - \cos(z_i, z_j)\bigr]\Bigr),
\qquad P = \{(i,j) : y_i \neq y_j\}
$$

Here *P* holds all ordered pairs of anchors in the batch with different word labels, and z_i^+ is the embedding of anchor *i*'s positive. The code is lines 162-189: `pos_sim[None, :] - neg_sim`, masked to different classes, `relu(margin - ·)`, then the mean.

**Optimisation:**
- Hugging Face Trainer (transformers 4.49), with its default AdamW.
- Learning rate 1.078 × 10⁻³. The model config overrides the 1e-3 in `conf/config.yaml`.
- Linear decay with no warmup, over `max_steps` = 2 epochs × all training frames. So the rate is in effect constant over the 3,800 steps actually run.
- Weight decay 6.07 × 10⁻³.
- Batch: 32 anchors per forward pass, so the negatives come from those 32, with gradient accumulation 2, which makes 64 anchors per update.
- Evaluation every 200 steps on the held-out frames.
- Early stopping with patience 3 on **eval loss**: the best checkpoint is step 3,200, and training stopped at step 3,800.
- Trainer seed 42 (the default). The train/eval split was not seeded; seeds 1 and 2 for Reviewer 2's question are running now and will be reported in `t9_seed_variability.csv`.

**About "0.83 mAP".**
- `eval_mAP` fits a logistic regression on the 10,000 held-out frames' embeddings and scores it on the same frames (macro average precision, `integrator.py:635-654`).
- So it measures how linearly separable the words are in the probe's space, in-sample on held-out frames. It is not retrieval accuracy.
- Suggested wording: "a linear classifier separates the words in the probe's space of 10,000 held-out frames with mean average precision 0.83".

**For Tanya to confirm:** the margin, learning rate and weight decay have the precision of a hyperparameter search (`conf/config.yaml` has a Ray Tune ASHA search with 200 trials). This repository has no record of that search. If it was run, the paper should say so and name its objective.

**Suggested text:** "The word probe is a linear map from 768-dimensional layer-8 frames to 32 dimensions, trained on single frames labelled with their word (11,512 words in train-clean-100, up to 10 frames per phone). For each anchor frame, a positive is another frame of the same word, and the negatives are the other frames in the batch that belong to different words. The loss is a hinge on cosine similarity, $\max(0, m - [\cos(z_i, z_i^+) - \cos(z_i, z_j)])$ with $m = 0.376$, averaged over all such pairs. We trained it with AdamW (learning rate $1.08 \times 10^{-3}$, weight decay $6.1 \times 10^{-3}$, batches of 32 with two-step gradient accumulation), and stopped early on held-out loss (best at step 3,200)."
