# Morph-2-Vec: Rule or Sound Pattern?

**Probing the English past tense in wav2vec 2.0, a speech model trained on raw audio only**

[![Paper](https://img.shields.io/badge/paper-PDF-b31b1b)](paper/final_paper.pdf)
[![Reproduce on CPU](https://img.shields.io/badge/reproduce-CPU%2C%20~5%20min-2ea44f)](#2-quick-start-rebuild-the-results-on-a-cpu-route-a-about-5-minutes)
[![View the notebook](https://img.shields.io/badge/view-notebook-orange)](https://nbviewer.org/github/bartkw12/Morph-2-Vec/blob/main/reproduce_paper.ipynb)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/python-3.11-3776ab)](environment.yml)

Bart Kowal, Nigel Flower, Tanya Djavaherpour · CAS 784, McMaster University, 2026

> **Does a self-supervised speech model learn that *walked* is "walk + past tense", or only that it ends in a [t] sound?**
>
> We test this with word analogies (*walk : walked :: play : ?*). We take the step from *walk* to *walked*, add it to *play*, and check whether the closest of 334,008 spoken words is *played*.

<p align="center">
  <img src="paper/figures/fig3_regular_step_to_irregular.png" width="900"
       alt="Two bar charts of the regular past-tense step applied to five verb classes. Left: in the word probe it reaches the right past form 78% of the time for regular verbs, but 0 to 43% for irregular classes, about the same as using no step at all. Right: the gain over no step is 28 points for regular verbs and close to zero for irregular ones.">
</p>
<p align="center"><sub><b>The regular "add -ed" step helps regular verbs, not irregular ones.</b> (a) How often the right past form is the closest word. Diamonds: the same score with no step at all. (b) What the step adds. Blue: word probe; orange: raw wav2vec 2.0. Hatched bars: fewer than 10 verbs. (Figure 3 of the paper.)</sub></p>

## Key findings

1. **We reproduced the original study.** All 8 cells of Figure 3 in [Gauthier et al. (2025)](https://aclanthology.org/2025.emnlp-main.1425/), and 41 of the 50 cells of their Figure 4, came out within a factor of two of the published values.
2. **The regular past is one shared step.** It finds the right word 77% of the time in the probe space, nearly as often as plural and verb *-s* (87–90%), and it transfers across the three endings [t], [d] and [ɪd].
3. **The step does not reach irregular verbs.** It adds 28 points [24, 32] for regular verbs over using the base word alone. No irregular class gains consistently across three probe-training runs.
4. **Its mistakes are sound-alikes.** When it misses, it usually lands on a word that sounds like the base but ends in [t] or [d]: *think* goes to *thanked*, not *thought*.
5. **The vowel change matters, not the tense.** In a small test, vowel-change steps carried over between real verbs (*sit : sat*) and unrelated words (*think : thank*) when both had the same vowel change: in the median trial, the right word was the closest one.

**Conclusion:** the model learns a past-tense rule that generalizes widely, but it is a largely phonological rule, not a morphological one.

## How it works

<p align="center">
  <img src="docs/figures/how_it_works.png" width="850"
       alt="Two panels. Left: LibriSpeech audio goes through wav2vec 2.0, layer 8; its vectors are used either as they are (768 numbers) or after a word probe (32 numbers), then averaged into one vector per spoken word for the analogy test. Right: the step from walk to walked is added to play, and the prediction lands near played, among grey dots for other words.">
</p>
<p align="center"><sub><b>From audio to an analogy.</b> If the past tense is one shared step, then walked − walk + play should land on <i>played</i>. We count how often the right word is the closest one (top-1). The right panel is a sketch, not data.</sub></p>

## At a glance

| | |
|---|---|
| **Model** | `facebook/wav2vec2-base`, not fine-tuned; layers 0–11 compared, main analyses at layer 8 |
| **Data** | LibriSpeech `train-clean-100` (100 hours) with word alignments: 334,008 spoken words of 32,046 types |
| **Method** | Word analogies (3CosAdd) in the raw activations and in a word-identity probe (768 → 32 dimensions) |
| **Compute** | One desktop PC (RTX 3080 Ti 12 GB, 32 GB RAM); layer sweep on a GPU cluster |
| **Reproducibility** | A CPU notebook rebuilds the result tables and figures from the saved results and checks 271 reported numbers against them |

## Team

| Who | Did |
|---|---|
| **Bart Kowal** | Moved the original cluster pipeline to one desktop PC and reproduced the original study; ran the past-tense experiments (verb classes, the regular step per class, no-step baseline, error analysis), the regular-ending false friends, and the probe-seed and pooling checks; built this repository |
| **Tanya Djavaherpour** | Layer sweep over layers 0–11 (Figure 1); comparison of two scoring rules, 3CosAdd and 3CosMul (Table 1); tests with standardized vectors (not in the paper) |
| **Nigel Flower** | Framing and hypotheses; the vowel-change false-friend analysis (Figure 4); the paper's Introduction and Discussion |

Claude Code (Anthropic) wrote much of the code and documentation under Bart's direction and review: see [Credits, license and AI use](#8-credits-license-and-ai-use).

---

## 1. What we added

This project builds on the code of Gauthier, Breiss, Leonard & Chang (2025), *Emergent morpho-phonological representations in self-supervised speech models* (EMNLP 2025; [paper](https://aclanthology.org/2025.emnlp-main.1425/), [code](https://github.com/hans/nnvb-public)). The repository began as a fork of theirs and is now separate; Jon Gauthier's two original commits are still at the start of its history. The core of `src/`, the configs in `conf/` and the pipeline notebooks come from their code, with our fixes. A copy of their paper is in [`Project-Research-Paper_Morpho.pdf`](Project-Research-Paper_Morpho.pdf).

On top of that, we added:

- **Windows and memory fixes**, so the whole pipeline (download, hidden-state extraction, probe training, analogies) runs on one desktop PC: 32 GB RAM and a 12 GB GPU. `scripts/run_pipeline.py` replaces the original Snakemake/bash workflow. Every fix is listed in [`CAS784/Project_Feasibility/Project_Feasibility.md`](CAS784/Project_Feasibility/Project_Feasibility.md) §8.
- **A reproduction of the original paper's -s analogies** (wav2vec2-base, layer 8, `train-clean-100`). All 8 cells of their Figure 3 and 41 of 50 cells of their Figure 4 are within a factor of two.
- **Two label fixes** that changed past-tense results:
  - the aligner writes [ɪd] as `IH D` or `AH D`, and the original code read only the first, which silently dropped 64 of 230 [ɪd] verbs;
  - the pipeline's "regular" flag admitted *dealt* and *meant*, which raised the Word space's mean rank for regular verbs from 5.1 to 87.
- **The past-tense experiments** (`scripts/past_tense/`): automatic verb classes, the regular step applied to each verb class, the random-pair floor, the no-step baseline and an error analysis.
- **Follow-up checks**: whether a regularized past even exists in the corpus; three probe-training seeds; pooling over the last third of each word; false friends for the regular endings (*coal : cold*).
- **Tanya's layer sweep and 3CosMul comparison** (Figure 1, Table 1): the past-tense analysis on every layer 0–11 (`scripts/layers/compare_layers.py`, `notebooks/layers/`), and 3CosMul as an option of the analogy code (`--analogy-method 3cosmul`). Tables and figures are in `outputs/feasibility/layers/` and `outputs/feasibility/layers678_3cosadd_vs_3cosmul/`.
- **Nigel's vowel-change false friends** (Figure 4): `notebooks/geometry/ablaut_analogy.ipynb`, with its table in `results/false_friends/ablaut/`.
- **A CPU notebook that rebuilds the results**, [`reproduce_paper.ipynb`](reproduce_paper.ipynb), and a list of 282 reported numbers with their sources, [`paper/numbers.csv`](paper/numbers.csv).

## 2. Quick start: rebuild the results on a CPU (route A, about 5 minutes)

No GPU and no speech data are needed. The trial-level results of the analogy runs are committed to this repository. In a fresh clone (Python 3.14, Windows), installing the packages took about 2.5 minutes and the notebook 25 seconds (75 seconds with the results bundle). The results themselves were made with Python 3.11.

```bash
git clone https://github.com/bartkw12/Morph-2-Vec.git
cd Morph-2-Vec
python -m venv .venv-cpu
source .venv-cpu/bin/activate          # Windows PowerShell: .venv-cpu\Scripts\Activate.ps1
pip install -r requirements-cpu.txt
# optional, 40 MB: the results bundle (see below); unzip it in the repo root
jupyter nbconvert --to notebook --execute reproduce_paper.ipynb --output reproduce_paper_run.ipynb
```

`reproduce_paper.ipynb` is also saved with its outputs, so it can be read on GitHub as is. It does the following:
1. Reruns the summary scripts on the committed per-trial results, and checks that every rebuilt table equals the committed one. All 24 match: 23 byte-identical, and Tanya's 3CosMul rows equal to within 1e-12.
2. Redraws Figures 2 and 3, and rebuilds Table 2.
3. Shows the follow-up checks (availability, regular-ending false friends, seeds, pooling).
4. Shows Figure 1 and Table 1 from Tanya's tables (Table 1's 3CosMul column recomputed from her per-trial results), and Figure 4 from Nigel's table.
5. Checks the numbers in `paper/numbers.csv` against these tables, and **stops with an error if any of them differs beyond rounding**. Of the 282 numbers, 271 pass and none fail. The other 11 are not checked: 7 are settings, hardware or run times with no table, and 4 are Figure 4's median ranks. Those come from Nigel's own probe, which is not included here; a second probe gives the same pattern ([`docs/discrepancies.md`](docs/discrepancies.md), D5).

**The results bundle** (`morph2vec_results_bundle_v1.zip`, 40 MB, attached to the `v1.0-final-paper` release) holds one file that is too large for git: the probe's vector for each of the 334,008 word tokens. With it, the notebook also recomputes the Word-space no-step baseline and three false-friend tables. Without it, those come from the committed tables, and the notebook says so. Unzip the bundle in the repository root. `scripts/paper/make_results_bundle.py` makes it, and its `MANIFEST.json` holds the SHA-256 hash that the notebook checks.

The notebook's source is `scripts/paper/build_reproduce_notebook.py`, and the steps themselves are in `scripts/paper/reproduce.py`. `python scripts/paper/reproduce.py` runs the same checks without Jupyter.

## 3. Paper → code

| Paper item | Script | Output (committed) | Runtime |
|---|---|---|---|
| Figure 1: layer sweep (Tanya) | `scripts/run_pipeline.py --layers 0-11`, then `scripts/layers/compare_layers.py` or `notebooks/layers/past_tense_layers.ipynb` | `outputs/feasibility/layers/tables/layers_conditions.csv`, `layers_best.csv`; `figures/fig_layers_conditions.*` | GPU cluster for the runs (12 layers, one probe each); about 1 min (CPU) for the analysis |
| Figure 2: same-class analogies | `scripts/paper/make_paper_figs.py`, from tables built by `scripts/feasibility/build_notebook.py` | `paper/figures/fig2_same_class_top1.*`; `outputs/feasibility/tables/table9_regular_vs_irregular.csv` | seconds (CPU) |
| Figure 3: regular step to each class | `scripts/past_tense/03_summarize.py`, `07_zero_offset_control.py`, `scripts/paper/make_paper_figs.py` | `paper/figures/fig3_regular_step_to_irregular.*`; `outputs/past_tense/tables/t1_transfer_summary.csv`, `t7_zero_offset.csv` | seconds (CPU) from the runs |
| Figure 4: vowel-change false friends (Nigel) | `notebooks/geometry/ablaut_analogy.ipynb` (`src/analysis/ablaut.py`; see `scripts/false_friends/ablaut/README.md`) | `results/false_friends/ablaut/ff_ablaut_ranks.csv` (pairs and trial counts as in the paper; ranks from a second probe, see section 2) | under 1 min, from the test-clean pipeline outputs |
| Table 1: 3CosAdd vs 3CosMul (Tanya) | `run_pipeline.py --stage analogy --analogy-method 3cosmul` (or `scripts/mac/run_layers_3cosmul.py`), then `notebooks/layers/layers678_3cosadd_vs_3cosmul.ipynb` | `outputs/feasibility/layers678_3cosadd_vs_3cosmul/tables/conditions.csv` (layer 8); 3CosMul per-trial results in `raw_results/` | GPU (or Apple MPS) per layer; seconds (CPU) for the table |
| Table 2: where the regular step lands | `scripts/paper/reproduce.py` (`table2`) | `outputs/past_tense/tables/t3_nearest_neighbours.csv` | seconds |
| Table 3: regular-ending false friends | `scripts/false_friends/regular_endings/00`–`05` | `outputs/false_friends/regular_endings/ff_summary.csv`, `ff_cross_endings.csv` (and the other `ff_*.csv` for the text) | about 1 min (CPU) |
| Reproduction of Gauthier et al. | `scripts/feasibility/build_notebook.py` | `outputs/feasibility/tables/table2_fig3_reproduction.csv`, `table3_*`, `table4_*` | seconds |
| Errors ending in [t]/[d], base + [t]/[d] | `scripts/past_tense/03_summarize.py`, `08_vocab_availability.py` | `outputs/past_tense/tables/t4_overreg_proxy.csv`, `outputs/final/tables/t8_*` | seconds |
| Probe seeds, last-third pooling | `scripts/past_tense/09_seed_probes.py`, `10_final_frames_pooling.py` | `outputs/final/tables/t9_seed_variability.csv`, `t10_final_frames_pooling.csv` | GPU, about 1 h per seed, 15 min for pooling |
| Numbers in the text | `paper/numbers.csv` (built by `scripts/paper/build_numbers_csv.py`) | checked by `reproduce_paper.ipynb` | — |

[`results/README.md`](results/README.md) lists the committed inputs: the three probe checkpoints and the reviewed false-friend item list.

## 4. Full reproduction from raw audio on a GPU (route B)

**Hardware.** NVIDIA GPU with 12 GB or more, 32 GB RAM, and about 115 GB of free disk per layer (about 620 GB for all 12 layers). Our runs used an RTX 3080 Ti under Windows 10.

**Environment.** `conda env create -f environment.yml` makes the `morph2vec` environment (Python 3.11). It pins the versions behind the paper, including the CUDA 12.8 build of PyTorch and the spaCy model `en_core_web_trf`. `requirements-lock.txt` lists every package version. Environment variables and VS Code setup: [Project_Feasibility.md §5](CAS784/Project_Feasibility/Project_Feasibility.md#5-setup-environment-vs-code-machine). Run every command from the repository root.

**Downloads.** The runner fetches these itself:

| What | Size | From |
|---|---|---|
| LibriSpeech `train-clean-100` | 5.95 GB | openslr.org/12 |
| LibriSpeech `test-clean` (smoke test) | 0.32 GB | openslr.org/12 |
| Montreal Forced Aligner word and phone alignments (Lugosch, 2019) | 0.58 GB | zenodo.org/records/2619474 |
| `facebook/wav2vec2-base` | 0.71 GB | Hugging Face (automatic) |

**Expected results.** A full run overwrites the committed per-trial results and tables in `outputs/`, so `git diff --stat outputs/` shows what your run changed, and `reproduce_paper.ipynb` then checks the paper's numbers against your tables. A retrained probe will differ a little from ours, because the paper's probe was trained before the train/eval split was seeded; `results/probes/seed42/` is the exact probe. Across our three probes, regular-to-regular top-1 is 78–80% and the regular step's gain is 28–32 points.

<details>
<summary><b>All commands, in order, with run times</b></summary>

The commands are the same in bash and PowerShell. Runtimes are from our run logs ([`outputs/past_tense/run_log.md`](outputs/past_tense/run_log.md), [`outputs/final/run_log.md`](outputs/final/run_log.md)).

```bash
# optional: keep a fast-disk copy of the 52 GB hidden states (bash: export MORPH2VEC_HOT_DIR=/fast/disk)
#   PowerShell: $env:MORPH2VEC_HOT_DIR = "F:/morph2vec_hot"
python scripts/run_pipeline.py --split test-clean --layers 8 --smoke                # smoke test (probe trained on 1,000 frames): 33 min after the downloads, about 10 GB of disk
python scripts/run_pipeline.py --split train-clean-100 --layers 8 --hot-dir F:/morph2vec_hot   # 8-9 h; resumes after a failure

# the reproduction tables (Figure 2): checks, per-trial export, the verb-pair sheet, the notebook
python scripts/feasibility/01_inventory_and_checks.py
python scripts/feasibility/02_export_compact_data.py
python scripts/feasibility/03_prepare_theory_materials.py   # writes the sheet that 01_make_classes.py reads
python scripts/feasibility/build_notebook.py --execute

# the past-tense experiments (Figure 3, Table 2, the in-text numbers)
python scripts/past_tense/01_make_classes.py                                        # seconds
python scripts/past_tense/02_run_analogies.py --model word                          # 13 min (GPU)
python scripts/past_tense/02_run_analogies.py --model wav2vec --hot-dir F:/morph2vec_hot   # 23 min (GPU)
python scripts/past_tense/03_summarize.py                                           # seconds
python scripts/past_tense/07_zero_offset_control.py --model word                    # under 1 min (GPU)
python scripts/past_tense/07_zero_offset_control.py --model wav2vec                 # 7 min, reads the 52 GB hidden states
python scripts/past_tense/08_vocab_availability.py                                  # seconds

# regular-ending false friends
python scripts/false_friends/regular_endings/00_token_index.py
python scripts/false_friends/regular_endings/01_token_means.py                      # reads the 2.2 GB probe embeddings
python scripts/false_friends/regular_endings/02_items_and_summary.py                # about 1 min
python scripts/false_friends/regular_endings/03_cross_endings.py
python scripts/false_friends/regular_endings/04_offset_alignment.py
python scripts/false_friends/regular_endings/05_homophones.py

# vowel-change false friends (Figure 4): a fully trained test-clean probe, then Nigel's notebook
python scripts/run_pipeline.py --split test-clean --layers 8                        # GPU; estimate: about 50 min after the downloads
jupyter nbconvert --to notebook --execute --inplace notebooks/geometry/ablaut_analogy.ipynb   # under 1 min

# layer sweep (Figure 1) and 3CosAdd vs 3CosMul (Table 1), Tanya: every layer, one probe per layer
python scripts/run_pipeline.py --split train-clean-100 --layers 0-11                # GPU; about 115 GB of disk per layer
python scripts/layers/compare_layers.py                                             # about 1 min (CPU) -> outputs/feasibility/layers/
python scripts/run_pipeline.py --split train-clean-100 --layers 6-8 --stage analogy --analogy-method 3cosmul   # reuses the probes
jupyter nbconvert --to notebook --execute --inplace notebooks/layers/layers678_3cosadd_vs_3cosmul.ipynb        # -> outputs/feasibility/layers678_3cosadd_vs_3cosmul/

# optional checks (GPU): two more probe seeds, last-third pooling
python scripts/past_tense/09_seed_probes.py --seeds 1 2                             # about 1 h 15 min per seed
python scripts/past_tense/10_final_frames_pooling.py                                # 15 min

# figures, then the numbers check
python scripts/paper/make_paper_figs.py
python scripts/paper/build_reproduce_notebook.py --execute
```

Tanya ran the layer sweep on a GPU cluster and the 3CosMul runs on a Mac (`scripts/mac/`, Apple MPS); [`scripts/layers/README.md`](scripts/layers/README.md) and [`scripts/scoring/README.md`](scripts/scoring/README.md) give the details. Layers are numbered as `hidden_states[L]`, 0–11, as everywhere in this repository. The sweep drew its own trials and trained its own probes, so its layer-8 values differ a little from the Figure 2 run's (`docs/discrepancies.md`, D1). Figure 4 uses a probe trained on test-clean, not the train-clean-100 probe behind the other results, and type-level scoring; [`scripts/false_friends/ablaut/README.md`](scripts/false_friends/ablaut/README.md) explains both and what reproduces.

</details>

## 5. Manual steps and decisions

<details>
<summary><b>What we filtered or decided by hand, and which results come from another machine</b></summary>

- **Verb classes are automatic** (`auto_class` in `scripts/feasibility/common.py`) and were not checked by hand. Of 949 base–past pairs, 64 are excluded: 50 that the rules flag for a human check (modals, *lay/lie*, *meant*, *dealt*, …) and 14 on the original authors' exclusion list. See `outputs/past_tense/tables/vbd_classes.csv`, column `exclude_reason`.
- **The regular-ending false-friend items were filtered by hand.** The rules are in `scripts/false_friends/regular_endings/ff_items.py`, and every dropped candidate has a reason. The reviewed list is `results/false_friends/ff_items.csv`; the scripts check the generated list against it.
- **The word probe was retrained**, because the original weights were not released. We used the hyperparameters in the original code (`conf/model/ffff_32.yaml`). The paper's probe is `results/probes/seed42/` (step 3,200), and seeds 1 and 2 are the robustness check.
- **Homophones count as errors** (*new* for *knew*). A lenient score is computed afterwards and changes top-1 by at most 0.8 points.
- **Judgments in the text**: the six example verbs of Table 2, and the classification of the 52 regularization-like misses ([`docs/discrepancies.md`](docs/discrepancies.md), D2).
- **Results from another machine or data split**:
  - Tanya ran the layer sweep on a GPU cluster (one probe per layer) and the 3CosMul runs on a Mac. The sweep's summary tables are committed, but its per-trial files are not.
  - Nigel's vowel-change false friends use a probe trained on `test-clean`. That probe is not in this repository, so the committed ranks come from Bart's test-clean probe, and the paper's four median ranks in Figure 4 cannot be rechecked here.
- **Differences between the paper's text and the data** that we found while writing it are listed in [`docs/discrepancies.md`](docs/discrepancies.md), with what was done about each.

</details>

## 6. Repository layout

<details>
<summary><b>What each folder holds</b></summary>

- **`reproduce_paper.ipynb`**: the quick start, from the committed results to the figures, tables and numbers.
- **`paper/`**: the paper (`final_paper.pdf`), its figures, `numbers.csv` and `revision_notes.md` (notes from the peer-review round).
- **`results/`**: small committed inputs: the probe checkpoints and the reviewed false-friend items.
- **`scripts/`**: the pipeline runner and summary script, and
  - `past_tense/` (01–10), `false_friends/regular_endings/` (00–06), `paper/` (figures, notebook, numbers, bundle), `showcase/` (this page's diagram and the social preview image);
  - `feasibility/` (the reproduction of the original study, first run as a feasibility study);
  - `layers/` (Tanya's layer sweep analysis), `scoring/` (notes on Table 1), `mac/` (Tanya's Mac scripts for the 3CosMul runs), `false_friends/ablaut/` (notes on Nigel's Figure 4).
- **`src/`**: the probe model, datasets, state-space and analogy code (from the original repository, with fixes; 3CosMul added), and Nigel's `analysis/ablaut.py` and `analysis/offsets.py`.
- **`notebooks/`**: pipeline stages run by the runner (`preprocessing/`, `analogy/`), `past_tense/run_past_tense.ipynb`, Tanya's layer notebooks (`layers/`), Nigel's Figure 4 notebook (`geometry/`), and the feasibility-study notebook (`feasibility/`).
- **`tested_unreported_results/`**: Tanya's runs with standardized vectors, kept but not in the paper.
- **`conf/`**: Hydra configs (`model/ffff_32.yaml` is the probe).
- **`outputs/`**: run outputs. Only the summary tables, the trial-level results and the run logs are committed: `feasibility/` (the reproduction runs; `layers/` and `layers678_3cosadd_vs_3cosmul/` hold Tanya's results), `past_tense/` (the past-tense run), `final/` (final-paper analyses and run log), `false_friends/`.
- **`docs/`**: working notes, the AI-use log and this page's figures ([`docs/README.md`](docs/README.md) lists each file).
- **`archive/`**: files the pipeline no longer uses, kept for the record ([`archive/README.md`](archive/README.md)).
- **`CAS784/Project_Feasibility/Project_Feasibility.md`**: setup, downloads, disk use and every bug fixed.

</details>

## 7. Troubleshooting

<details>
<summary><b>Memory, speed, disk space and Windows</b></summary>

- **Out of memory in preprocessing or hidden-state extraction**: fixed by a streaming HDF5 writer and compact indices. If it still happens, close other programs; 32 GB RAM is the minimum we tested.
- **Slow analogies on consumer GPUs**: float64 is very slow on GeForce cards, so the analogy code uses float32.
- **HDF5 file locking on Windows**: the scripts set `HDF5_USE_FILE_LOCKING=FALSE` themselves.
- **A small C: drive**: keep the conda environments, the package cache and the Hugging Face cache on another drive (Project_Feasibility.md §5).
- **The PC sleeps during long runs**: Windows pauses GPU jobs when it sleeps. Our long jobs requested a keep-awake state.

More in [Project_Feasibility.md §14](CAS784/Project_Feasibility/Project_Feasibility.md#14-troubleshooting-notes).

</details>

## 8. Credits, license and AI use

- **Original code**: Gauthier, Breiss, Leonard & Chang (2025) ([paper](https://aclanthology.org/2025.emnlp-main.1425/), [code](https://github.com/hans/nnvb-public)), MIT License ([`LICENSE`](LICENSE), copyright Jon Gauthier). This repository began as a fork of that code and keeps Jon Gauthier's two original commits. Our changes are under the same license, with our own copyright line.
- **Citation**: to cite this work, use GitHub's *Cite this repository* button (from [`CITATION.cff`](CITATION.cff)). Please also cite Gauthier et al. (2025).
- **Data**: LibriSpeech (Panayotov et al., 2015, CC BY 4.0), alignments by Lugosch (2019), `facebook/wav2vec2-base` (Baevski et al., 2020).
- **Team contributions**: [`CONTRIBUTIONS.md`](CONTRIBUTIONS.md).
- **AI use**: Claude Code (Anthropic) wrote much of the code, the analysis scripts and the documentation, under Bart's direction and review. The final-paper work is logged in [`docs/ai_use_log.md`](docs/ai_use_log.md), with the commands in [`outputs/final/run_log.md`](outputs/final/run_log.md). The paper's Acknowledgments describe each author's use of AI.

## 9. What's next

These ideas follow from the paper's Discussion and Limitations:

- **Repeat the vowel-change test on more speech.** It rests on 12 real-verb pairs and 8 false-friend pairs, with a probe trained on five hours of speech. The next step is `train-clean-100`, the 100-hour set behind our other results.
- **Try models that learn from words or whole utterances**, such as Whisper's text decoder. wav2vec 2.0 learns by filling in about 25 ms of speech at a time, which nearby sound largely determines.
- **Measure directly whether past-tense steps point the same way.** Analogy scores also depend on how crowded the space around a word is. We began this for the regular endings.
- **Use more verbs and more kinds of speech.** Two irregular classes have only 5 and 2 verbs, the classes were not checked by hand, and all the speech is read aloud from one corpus.
