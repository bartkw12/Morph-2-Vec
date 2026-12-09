# scripts/false_friends/ablaut/: vowel-change false friends (Figure 4). Owner: Nigel

**Status (2026-12-09): waiting for Nigel.** Until his code arrives, `reproduce_paper.ipynb` shows "waiting for Nigel's false-friend results" for Figure 4. The regular-ending false friends (Bart) are in `../regular_endings/`.

## What we need from Nigel

1. **The code** that selected the ablaut and false-friend pairs and scored the analogies, as it was run. Change hard-coded paths to command-line options that default to the repo's `outputs/...` layout.
2. **The item lists**: the 12 ablaut pairs and 8 false-friend pairs (and the candidates that were dropped, with the reason), as `results/false_friends/ablaut_items.csv`. These are hand-made inputs, like `results/false_friends/ff_items.csv`.
3. **The probe.** Which probe produced Figure 4? The paper says "the Word probe trained on LibriSpeech test-clean (layer 8)". Bart's PC has a test-clean probe with checkpoints 5000-5800: is it that one, and which checkpoint?
4. **The exact commands**, with the split, the threshold ("1,292 types with at least five tokens": at least 5, or more than 5?), and the hardware and runtime.
5. **Scoring details.** Type-level vectors (mean over up to 100 tokens); candidates are all types except *a*, *b*, *c*; homophones of the target count as hits; trial counts per condition (2-10 same-alternation, 52-130 others; 312 regular, 1,000 random).
6. **The output table**, `results/false_friends/ablaut/ff_ablaut_ranks.csv`, one row per trial:

| Column | Meaning |
|---|---|
| `condition` | e.g. `ablaut -> false friend (same vowel)`, as Figure 4's rows |
| `a`, `b`, `c`, `d` | the four words |
| `rank` | rank of *d* among word types (0 = nearest) |

Optional, if the analysis is rerun on train-clean-100 (handoff §5.6): the same table from the train-clean-100 probe, with `split` as an extra column.
