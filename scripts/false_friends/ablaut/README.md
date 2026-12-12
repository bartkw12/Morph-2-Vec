# Vowel-change (ablaut) false friends: Figure 4. Owner: Nigel

**Status (2026-12-11):** the code is in the repository (Nigel's PR #1). We are waiting for one thing: Nigel's test-clean probe, which produced the paper's median ranks.

## Where the code is

- `notebooks/geometry/ablaut_analogy.ipynb`: picks the pairs, builds the trials, ranks the targets, draws the figures and writes `results/false_friends/ablaut/ff_ablaut_ranks.csv` (+ `.json`).
- `src/analysis/ablaut.py`: finding vowel-change pairs and false friends, sampling trials, 3CosAdd ranks.
- `src/analysis/offsets.py`: word-token and word-type vectors and offset geometry. It is also used by the exploratory `notebooks/geometry/past_tense_offsets.ipynb`; no number in the paper comes from that notebook.

## How to run it

It needs the test-clean pipeline outputs with a fully trained test-clean probe (not the smoke test):

```bash
python scripts/run_pipeline.py --split test-clean --layers 8          # GPU; estimate: about 50 min after the downloads
jupyter nbconvert --to notebook --execute --inplace notebooks/geometry/ablaut_analogy.ipynb   # under 1 min
```

The estimate is the smoke test's 33 minutes plus about 18 minutes of probe training (the checkpoint times of Bart's test-clean run, 2026-10-16). The notebook sets `MORPH2VEC_DATASET=librispeech-test-clean`, which `scripts/feasibility/common.py` reads to find that split's outputs. The raw-wav2vec section reads `outputs/hidden_states/w2v2_8/librispeech-test-clean.h5` (3 GB) if it is there.

## What the analysis does

- **Ablaut pairs**: irregular VBD pairs (both words with ≥5 tokens in test-clean) whose most common pronunciations differ in exactly one vowel: 12 pairs, 11 vowel changes.
- **False friends**: unrelated word pairs that differ by one of those vowel changes. Removed: inflected forms in the pipeline's list (its `random` control rows are not inflections and are left out), words that sound like one, words lemminflect reads as inflections, function words, words under 3 letters, and a short hand list of related pairs (`EXCLUDE_FF`). Result: 8 pairs, 6 vowel changes.
- **Trials** *a : b :: c : d*, seed 42, up to 1,000 per condition; split by same or different vowel change where both pairs have one.
- **Scoring** (differs from the main analysis): type-level vectors (the mean over tokens of the mean over frames); candidates are the 1,292 test-clean types with ≥5 tokens, except *a*, *b* and *c*; a word pronounced like *d* counts as a hit.

## The probe and what reproduces

The word pairs and every trial count do not depend on the probe, and they reproduce on Bart's PC exactly as in the paper. The ranks do depend on it. The committed table was ranked with Bart's own test-clean probe (checkpoint 5200; its `.json` records the embeddings' SHA-256), which gives median ranks of 4.5 and 5 / 13 to 32 / 71.5, where the paper (Nigel's probe) has 5 / 14.5 to 34 / 86.5: the same pattern. When Nigel's probe arrives:

1. Put its best checkpoint folder (`pytorch_model.bin`, `config.json`, `trainer_state.json`) in `results/probes/test_clean_nigel/`.
2. Embed test-clean with it (the pipeline's `embed` stage, `scripts/extract_model_embeddings.py`), rerun the notebook, and check that the `.json` names the new embeddings.
3. In `scripts/paper/build_numbers_csv.py`, set the status of `fig4_14` to `fig4_17` to `draft` and rerun `build_reproduce_notebook.py --execute`.
