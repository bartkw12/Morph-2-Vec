# Revision notes for the final paper

> Notes written during the course's peer-review round, kept for the record. The finished paper is [`final_paper.pdf`](final_paper.pdf). The checkboxes below were never ticked, so they do not show which changes were made.

For Bart and Tanya. Each section gives the numbers with their source and a suggested sentence or two. The paper's LaTeX is not edited here. Sections follow `final_paper_claude_code_handoff.md` §5. Added 2026-12-08.

## To change in the LaTeX before submission (Bart, agreed 2026-12-09)

Bart agreed to recommendations 1-7 on 2026-12-09. Tick each box when the change is in Overleaf.

**The two sentences the seed runs break (§6.1, D3):**
- [ ] **"adds at most 4 points".** It appears in three places: the Abstract ("the regular offset adds at most 4 points over a no-step baseline"), Results ("for irregular targets, it added at most 4 points: semi-regular 4% vs. 0% ...") and the Discussion ("the step added at most 4 points for any irregular class"). Replace with "no irregular class gains consistently across three probe-training runs". In Results, give the paper probe's numbers plus the seed range: semi-regular +4.5 / -5 / -6, devoicing +3 / +20 / +20 (5 verbs, CIs span zero).
- [ ] **"one/single probe-training run".** It appears in the Methods ("We report a single training run"), the start of Results ("all past tense results come from one probe training run"), Diagnosis ("or on our single probe-training run") and Limitations ("Our results come from a single probe-training run"). Replace with the three-seed result (§6.1 suggested text).

**Other agreed changes:**
- [ ] 1. The 6%: give the breakdown (16 unrelated words, 24 accepted alternative pasts, 12 true overregularizations). Add the availability result (19 of 71 verbs; 21% [11, 33] vs 0%). Soften the Discussion's "Only 6% of errors were of this kind" (§5.1, D2).
- [ ] 2. "0.83 mAP" becomes a linear-separability statement, with 0.83-0.84 across three runs (§5.4).
- [ ] 3. Analogy test: add "both words of a pair needed at least 6 spoken tokens" (§5.3).
- [ ] 4. "Published hyperparameters" becomes "the hyperparameters released with the original code" (§5.4).
- [ ] 5. "Every single trail averages up to 250 token-level instances" becomes "Each trial averages over up to 250 pairings of spoken tokens; distances are averaged, not vectors" (typo "trail" too) (§5.3).
- [ ] 6. Layer 8 (updated 2026-12-17 with Tanya's sweep; §5.2, D1): in the "Best layer" paragraph, the regular past is best at **layer 7** (Word 1.9, Wav2Vec 4.2), the irregular past at **layer 8** for Word (1,338 vs 1,519 at layer 7) and at **layer 7** for Wav2Vec (1,267 vs 1,721 at layer 8). The draft numbers each of these one layer too high, and prints 1,519 as 1,520. Label Figure 1 and Table 1 as coming from the sweep (one probe per layer). Keep only one of the two "Best layer" paragraphs.
- [ ] 7. Delete "Averaging all word frames may weaken short word-final stop consonants" from Diagnosis and use the pooling result instead (§5.5).

**Found by the numbers check (`reproduce_paper.ipynb`, 2026-12-09):**
- [ ] Methods, Analogy test: homophones change results "by less than 0.8 percentage points" → "by at most 0.8 percentage points". The largest change is exactly 0.8 points (Word, devoicing → regular; `docs/discrepancies.md` D4). All 271 checkable numbers (the draft's and the new ones in these notes) match the rebuilt or committed tables within rounding, with the layer correction of item 6; 4 wait for Nigel's probe (updated 2026-12-17).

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

**Resolved with Tanya's sweep (2026-12-17, PR #3):** Table 1's 3CosAdd column is the sweep's layer 8, and its 3CosMul column matches her 3CosMul runs. The sweep numbers layers as `hidden_states[L]`, like our pipeline. The text's six values are all in the sweep, one layer lower than the text says, so the text is off by one (checklist item 6). The sweep's layer 8 still differs from the Figure 2 run's, because it has its own trials and probes.

**Suggested text:** "Figure 1 repeats the analysis at every layer (one probe trained per layer, separate trials). The regular past is best at layer 7 in both spaces (Word 1.9, Wav2Vec 4.2 mean rank); the irregular past is best at layer 8 in the Word space (1,338 vs 1,519 at layer 7) and at layer 7 in the Wav2Vec space (1,267 vs 1,721 at layer 8). We report layer 8, the layer of the original study, throughout."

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
- Trainer seed 42 (the default). The train/eval split was not seeded. Seeds 1 and 2 (Reviewer 2's question) are in §6.1 below.

**About "0.83 mAP".**
- `eval_mAP` fits a logistic regression on the 10,000 held-out frames' embeddings and scores it on the same frames (macro average precision, `integrator.py:635-654`).
- So it measures how linearly separable the words are in the probe's space, in-sample on held-out frames. It is not retrieval accuracy.
- Suggested wording: "a linear classifier separates the words in the probe's space of 10,000 held-out frames with mean average precision 0.83".

**Where the hyperparameters come from (resolved 2026-12-09, no need to ask Tanya).** `conf/model/ffff_32.yaml` holds the same margin, learning rate and weight decay in the original authors' "init" commit (cde214d, 2025-06-08), before any of our commits. They are the original authors' released values, presumably the output of their own search (the Ray Tune ASHA setup in `conf/config.yaml`). The draft's "we used published hyperparameters" is therefore correct. Suggested precision: "the hyperparameters released with the original code".

**Suggested text:** "The word probe is a linear map from 768-dimensional layer-8 frames to 32 dimensions, trained on single frames labelled with their word (11,512 words in train-clean-100, up to 10 frames per phone). For each anchor frame, a positive is another frame of the same word, and the negatives are the other frames in the batch that belong to different words. The loss is a hinge on cosine similarity, $\max(0, m - [\cos(z_i, z_i^+) - \cos(z_i, z_j)])$ with $m = 0.376$, averaged over all such pairs. We trained it with AdamW (learning rate $1.08 \times 10^{-3}$, weight decay $6.1 \times 10^{-3}$, batches of 32 with two-step gradient accumulation), and stopped early on held-out loss (best at step 3,200)."

## 5.5 Pooling over the last third of the word (Reviewer 2: "does averaging hide the ending?")

**Source:**
- Table: `outputs/final/tables/t10_final_frames_pooling.csv`.
- Script: `scripts/past_tense/10_final_frames_pooling.py`.
- Run-log rows 48-50.
- The trials are the same 1,000 per condition (seed 42) as the paper. Only the token vectors change: the mean of the last ceil(n/3) frames of each token instead of all its frames. The no-step baseline is pooled the same way.

**Word space, regular step applied to each class (top-1, 95% CI over target verbs):**

| Target class | Mean pooling (paper) | No step | Gain | Last third | No step | Gain |
|---|---|---|---|---|---|---|
| regular (560 verbs) | 77.8% | 50.2% | +28.3 [24.3, 32.3] | 32.7% | 12.3% | +22.0 [18.3, 25.7] |
| semi-regular (19) | 4.4% | 0.0% | +4.5 [0.7, 9.3] | 0.6% | 0.0% | +0.6 [0.1, 1.4] |
| devoicing (5) | 43.1% | 40.0% | +2.9 [-31.8, 37.5] | 2.9% | 20.0% | -17.1 [-57.5, 4.5] |
| vowel change (71) | 14.1% | 12.7% | +2.1 [-3.6, 7.6] | 4.5% | 5.6% | -1.1 [-6.4, 3.6] |
| suppletive (2) | 0% | 0% | 0 | 0% | 0% | 0 |

Random-pair floors with the last third: 0.6% to 3.0%.

**Reading:**
- Pooling over the end of the word makes every condition worse, the regular one included (median rank 0 → 3).
- The regular step still adds 22 points over its baseline.
- No irregular class gains.
- So mean pooling is not hiding an ending that the regular step could otherwise reach. The final frames alone are a weaker word representation for this probe. It was trained on frames from every part of the word, so this tests the pooling, not a probe built for word endings.

**Suggested text:** "Averaging over a word's frames could dilute a short final stop. Pooling only the last third of each token's frames instead lowered accuracy in every condition (regular targets 33%, no-step baseline 12%). The regular step still added 22 points [18, 26], and it added nothing for any irregular class."

## 6.1 Probe seeds (Reviewer 2: "the probe was trained only once")

**Source:**
- Table: `outputs/final/tables/t9_seed_variability.csv`.
- Script: `scripts/past_tense/09_seed_probes.py`.
- Run-log rows 28-31 and 42-47.
- Two new probes, trainer seeds 1 and 2, with the train/eval split also seeded. Everything else is the same as the paper's probe, including the analogy trials (seed 42).

| | Paper's probe (seed 42) | Seed 1 | Seed 2 |
|---|---|---|---|
| Best step (early stopping on eval loss) | 3,200 | 3,600 | 4,400 |
| Validation mAP | 0.832 | 0.828 | 0.842 |
| Regular → regular top-1 | 77.8% [74.5, 80.9] | 80.4% [77.5, 83.2] | 78.4% [75.4, 81.1] |
| Regular step gain over no step, regular targets | +28.3 [24.3, 32.3] | +31.7 [27.8, 35.9] | +28.8 [25.0, 32.9] |
| Gain, semi-regular (19 verbs) | +4.5 [0.7, 9.3] | -5.3 [-18.7, 5.3] | -5.9 [-18.3, 2.9] |
| Gain, devoicing (5 verbs) | +2.9 | +19.5 [-25.4, 52.6] | +20.1 [-14.4, 50.1] |
| Gain, vowel change (71 verbs) | +2.1 | +2.3 [-4.7, 9.1] | -1.8 [-9.1, 5.0] |
| Vowel-change misses ending in [t]/[d] | 66.1% [58.4, 73.5] | 67.1% [59.2, 74.9] | 65.3% [57.1, 73.6] |
| Vowel-change misses that are base + [t]/[d] | 6.1% | 8.1% | 7.5% |

**Reading:**
- The main results hold for all three probes:
  - regular transfer of 78-80%;
  - a regular gain of 28-32 points, every CI above zero;
  - about two thirds of vowel-change misses ending in [t]/[d];
  - 6-8% base + [t]/[d] misses.
- **Two sentences in the draft depend on the probe:**
  - "Added at most 4 points": with seeds 1 and 2, devoicing gains about 20 points. That class has 5 verbs, and the CIs run from -25 to +53, so the gain is one verb.
  - The only irregular gain whose CI excludes zero, semi-regular +4.5 with the paper's probe, becomes -5 and -6 with the other two probes. In both, 2 of the 19 semi-regular pasts are already nearest without a step.

**Suggested text:** "To check that the results do not depend on one training run, we retrained the probe with two further seeds. Regular-to-regular accuracy was 78-80%, and the regular step's gain over the no-step baseline was 28-32 points with every CI above zero. No irregular class showed a gain that held across probes: the semi-regular gain of 4 points with our main probe was -5 and -6 with the others, and devoicing (5 verbs) varied between +3 and +20 points with CIs spanning zero."
Abstract and Discussion: replace "adds at most 4 points" with "adds no reliable gain (no irregular class gains consistently across three probe-training runs)".

## 6.2 False friends for the regular endings (new Results paragraph; Limitations)

**Source:**
- Tables: `outputs/false_friends/regular_endings/ff_cross_endings.csv` (gains), `ff_summary.csv` (pair counts), `ff_offset_alignment.csv`, `ff_homophones.csv`.
- Scripts: `scripts/false_friends/regular_endings/00`–`05`. The reviewed items are in `results/false_friends/ff_items.csv`.
- Write-up: Bart's results of 3 Dec. Every number below is in `paper/numbers.csv` (rows `ffre_*`) and checked by `reproduce_paper.ipynb`.
- No new analogy run. The October runs already contain the false-friend experiments; the only new computation is the no-step baseline for the false-friend pairs.

**Word space, gain of the step over the no-step baseline (top-1 points, 95% CI over target verbs):**

| Target ending | Step from a real regular verb | Step from a false friend | False-friend pairs |
|---|---|---|---|
| [d] (*played*) | +24 [17, 29] | +15 [7, 23] | 9 (*coal → cold*) |
| [t] (*walked*) | +28 [18, 39] | −26 [−35, −18] | 33 (*way → weight*) |
| [ɪd] (*wanted*) | +31 [24, 38] | +8 [−1, 16] | 4, descriptive |

**Reading:**
- A false-friend step works where it sounds like a real past: [d] after a sonorant (*coal → cold*).
- It fails where it does not. Almost every [t] false friend adds [t] after a vowel or sonorant, where a real past would add [d] (*play → plate* versus *play → played*).
- The [t] false friends' offsets barely align with the real [t] offset (median cosine 0.12, against 0.88 for real [t] verbs).
- Same sound, different word: in all 6 homophone pairs, the past (*missed*) aligns better with the regular offset than the non-past (*mist*). The sounds are identical, so the difference comes from context. The non-past words are mostly nouns or adjectives, so this may reflect "verb" rather than "past".

**Suggested text (Results):** "False friends for the regular endings test whether the regular step needs a real verb. A step from a false-friend pair that adds a final [d] after a sonorant (*coal : cold*, 9 pairs) still raised accuracy on real [d] pasts by 15 points [7, 23], against 24 [17, 29] for a step from a real verb. A false-friend [t] step (*way : weight*, 33 pairs) lowered accuracy by 26 points [−35, −18], while a real [t] step raised it by 28 [18, 39]; the [t] false friends add [t] after a vowel or sonorant, where a real past ends in [d], and their offsets barely align with the real [t] offset (median cosine 0.12 vs. 0.88). In all 6 homophone pairs, the past (*missed*) aligned better with the regular offset than its homophone (*mist*)."

**Changes elsewhere:**
- Limitations: delete "False friends for the regular endings (e.g., *sly–slide*) remain untested" and the sentence on measuring offset alignment directly. Add: 9 [d] and 4 [ɪd] false-friend pairs; 6 homophone pairs; the alignment and homophone checks are in the Word space only; the item list was filtered by one author unless Nigel reviews `ff_items.csv`.
- Discussion and the last sentence of Limitations: "a phonological rule, not a morphological one" is too strong for regular verbs. Suggested: "mostly phonological, and sensitive to the sound before the ending, with a trace that the sound alone does not carry".

## 7. Notes for Tanya and Nigel

Bart forwards these. Each item names the review request it answers (the handoff's Appendix A, #1–16).

**Tanya:**
- **Received in PR #3 (2026-12-17), thank you.** The sweep and the 3CosMul code and tables are on `main`. Every Table 1 number checks against your tables, and route A recomputes the 3CosMul column from your per-trial results.
- **Layer 8 (#7, #8; §5.2, D1).** Your table shows the "Best layer" paragraph numbers layers one too high: regular best at layer 7 (not 8), irregular Word at 8 (not 9), irregular Wav2Vec at 7 (not 8); and 1,519.499 is printed as 1,520. Please fix the paragraph (suggested text in §5.2) and keep only one of the two "Best layer" paragraphs. If Figure 1's x-axis is labelled 1–12, relabel it 0–11 instead.
- **Probes per layer (#6).** One sentence and the Figure 1 caption: a separate probe was trained for each layer on train-clean-100 (your `run_pipeline.py --layers 0-11` run); please confirm.
- **Table 1 (#16).** Explain the 3CosMul jump in the Word space (regular 4.4 → 42.6), or shorten the paragraph.
- **What we changed:** the README (your merge had brought back four sections of the old README after §8; your "Past tense across layers" text is now in §1, §3, §4 and `scripts/layers/README.md`), and three notebook outputs that printed your home folder (now `<repo>`). `outputs/feasibility/layers/past_tense_layers.pdf` still prints it: replace or remove it if you prefer.
- **Word probe (#12, #14; §5.4, §6.1).** The architecture, the exact loss, the optimiser and the "0.83 mAP" wording are in §5.4 above, with suggested text. The hyperparameters come from the original code (the authors' first commit), so "the hyperparameters released with the original code". Two more seeds are done (§6.1): replace "We report a single training run". The seed runs took 34 and 37 minutes, so "25–37 minutes".

**Nigel:**
- **Figure 4 (#4, #5).** ~~Please send the code~~ Received in PR #1 (2026-12-11), thank you. Still needed: **your test-clean probe** (the best checkpoint folder: `pytorch_model.bin`, `config.json`, `trainer_state.json`; about 100 KB), because the median ranks depend on it. Put *n* under each box of Figure 4.
- **What we changed in your notebook** (`notebooks/geometry/ablaut_analogy.ipynb`, on `final-paper`; `docs/discrepancies.md` D5):
  - It runs top to bottom now: the scratch cells (`A`, `V.loc["consumer"]`, the `tok` example, and the three cells that showed `rank_probe` before it was computed) are removed. A last section saves `results/false_friends/ablaut/ff_ablaut_ranks.csv` and a `.json` naming the embeddings.
  - The inflected-form filter leaves out the inflection list's `random` rows. They are control pairs, resampled in every pipeline run. On Bart's run *think* is in them, which dropped *think/thank* (7 false friends instead of 8). Without them, Bart's data give your 12 ablaut pairs, 8 false friends and every trial count. Your paper numbers do not change.
  - `scripts/feasibility/common.py` now reads `MORPH2VEC_DATASET` (your local copy must have had this; the PR did not include it).
  - The saved outputs no longer show local paths (a PyTables warning). `past_tense_offsets.ipynb` is unchanged otherwise.
- **`past_tense_offsets.ipynb`: the sanity check.** "max |W h + b − saved|" prints 2.26, not about 0, although the later check that hidden-space offsets map onto probe offsets passes. Worth a look before anything from it goes into the paper.
- **Raw wav2vec ranks differ between your run and Bart's** on identical trials (e.g. ablaut → ablaut, different vowel: median 11 vs 5), and your data had 46 unfiltered candidate pairs where Bart's have 48. So your pipeline outputs (pronunciations, hidden states) are not identical to Bart's. The paper reports no raw-space Figure 4 number, so this matters only if one is added.
- **Scoring differs from the main analogies.** Your analysis ranks word types and excludes *a*, *b* and *c*. The main analogies rank tokens and exclude only *c* (§5.3). Say so where both appear.
- **A larger matched comparison (#4).** Reviewer 1 asked for more items, and rerunning the same 12 + 8 does not give more. If there is time: apply the same selection rules to the train-clean-100 vocabulary (32,046 types), review the list, and report *n* for every cell. The candidate set there is far larger than test-clean's 1,292 types, so the ranks cannot be compared directly with the current Figure 4.
- **Review the regular-ending items.** `results/false_friends/ff_items.csv` (121 candidates, 46 kept, a reason for each drop) uses the same rules as your vowel-change items. If you review it, the Limitations can drop "filtered by one author".
- **Discussion and Introduction (#1, #3, #9, #10, #11).**
  - Narrow the conclusion to what analogy tests show: a failed linear offset does not rule out other encodings of tense, and a dual-route account also predicts weak transfer to irregular verbs.
  - Replace "phonological rule": many misses are existing words that sound like the base (§5.1; D2: 16 of the 52 regularization-like misses are unrelated words such as *seed*).
  - Define allomorph, ablaut and suppletion with examples, frame the question more broadly, and state the predictions of each hypothesis directly (a small table).
