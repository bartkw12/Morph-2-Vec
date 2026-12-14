# Morph-2-Vec: Rule or Sound Pattern? Probing the English Past Tense in wav2vec 2.0

**Bart Kowal, Nigel Flower, Tanya Djavaherpour** (CAS 784, Group 3, McMaster University). Final paper: [`paper/final_paper.pdf`](paper/final_paper.pdf).

We ask whether wav2vec 2.0, a speech model trained on raw audio only, represents the English past tense as a morphological category or as a sound pattern. We use word analogies (*walk : walked :: play : ?*) in raw layer-8 activations and in a word-identity probe, on 100 hours of LibriSpeech. The regular past is a shared step that transfers across [t], [d] and [ɪd] (77–80% top-1, three probe-training runs). Applied to irregular verbs, though, it adds no reliable gain over the base word alone. Its misses land on stop-final words that sound like the base (*think → thanked*), which points to a sound pattern rather than tense.

This repository is a fork of the code for Gauthier, Breiss, Leonard & Chang (2025), *Emergent morpho-phonological representations in self-supervised speech models* (EMNLP 2025; [`Project-Research-Paper_Morpho.pdf`](Project-Research-Paper_Morpho.pdf)). The original commits are by Jon Gauthier.

---

## 1. What we added

- **Windows and memory fixes**, so the whole pipeline (download, hidden-state extraction, probe training, analogies) runs on one desktop PC: 32 GB RAM and a 12 GB GPU. `scripts/run_pipeline.py` replaces the original Snakemake/bash workflow. Every fix is listed in [`CAS784/Project_Feasibility/Project_Feasibility.md`](CAS784/Project_Feasibility/Project_Feasibility.md) §8.
- **A reproduction of the original paper's -s analogies** (wav2vec2-base, layer 8, `train-clean-100`). All 8 cells of their Figure 3 and 41 of 50 cells of their Figure 4 are within a factor of two.
- **Two label fixes** that changed past-tense results:
  - the aligner writes [ɪd] as `IH D` or `AH D`, and the original code read only the first, which silently dropped 64 of 230 [ɪd] verbs;
  - the pipeline's "regular" flag admitted *dealt* and *meant*, which raised the Word space's mean rank for regular verbs from 5.1 to 87.
- **The past-tense experiments** (`scripts/past_tense/`): automatic verb classes, the regular step applied to each verb class, the random-pair floor, the no-step baseline and an error analysis.
- **New analyses for the final paper**: whether a regularized past even exists in the corpus; three probe-training seeds; pooling over the last third of each word; false friends for the regular endings (*coal : cold*).
- **Tanya's layer sweep and 3CosMul comparison** (Figure 1, Table 1). These were run outside this repository; their code and tables go in `scripts/layers/`, `scripts/scoring/` and `results/` (see the READMEs there).
- **Nigel's vowel-change false friends** (Figure 4): `notebooks/geometry/ablaut_analogy.ipynb`, with its table in `results/false_friends/ablaut/`.
- **A CPU notebook that rebuilds the paper**, [`reproduce_paper.ipynb`](reproduce_paper.ipynb), and a list of every number in the paper with its source, [`paper/numbers.csv`](paper/numbers.csv).

## 2. Quick start: rebuild the paper on a CPU (route A, about 5 minutes)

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
1. Reruns the summary scripts on the committed per-trial results, and checks that every rebuilt table equals the committed one. All 23 are byte-identical.
2. Redraws Figures 2 and 3, and rebuilds Table 2.
3. Shows the new analyses (availability, regular-ending false friends, seeds, pooling).
4. Shows Figure 4 from Nigel's table, and Figure 1 and Table 1 once Tanya's tables are in `results/`. Until then, it says what it is waiting for.
5. Checks all 278 numbers in `paper/numbers.csv` against the rebuilt tables, and **stops with an error if any number differs from the paper beyond rounding**.

**The results bundle** (`morph2vec_results_bundle_v1.zip`, 40 MB, attached to the `v1.0-final-paper` release) holds one file that is too large for git: the probe's vector for each of the 334,008 word tokens. With it, the notebook also recomputes the Word-space no-step baseline and three false-friend tables. Without it, those come from the committed tables, and the notebook says so. Unzip the bundle in the repository root. `scripts/paper/make_results_bundle.py` makes it, and its `MANIFEST.json` holds the SHA-256 hash that the notebook checks.

The notebook's source is `scripts/paper/build_reproduce_notebook.py`, and the steps themselves are in `scripts/paper/reproduce.py`. `python scripts/paper/reproduce.py` runs the same checks without Jupyter.

## 3. Paper → code

| Paper item | Script | Output (committed) | Runtime |
|---|---|---|---|
| Figure 1: layer sweep (Tanya) | `scripts/layers/` (to come) | `results/layers/layer_sweep.csv` | GPU, about 3.5 h per layer |
| Figure 2: same-class analogies | `scripts/paper/make_paper_figs.py`, from tables built by `scripts/feasibility/build_notebook.py` | `paper/figures/fig2_same_class_top1.*`; `outputs/feasibility/tables/table9_regular_vs_irregular.csv` | seconds (CPU) |
| Figure 3: regular step to each class | `scripts/past_tense/03_summarize.py`, `07_zero_offset_control.py`, `scripts/paper/make_paper_figs.py` | `paper/figures/fig3_regular_step_to_irregular.*`; `outputs/past_tense/tables/t1_transfer_summary.csv`, `t7_zero_offset.csv` | seconds (CPU) from the runs |
| Figure 4: vowel-change false friends (Nigel) | `notebooks/geometry/ablaut_analogy.ipynb` (`src/analysis/ablaut.py`; see `scripts/false_friends/ablaut/README.md`) | `results/false_friends/ablaut/ff_ablaut_ranks.csv` (pairs and trials; ranks from Bart's test-clean probe until Nigel's is committed) | under 1 min, from the test-clean pipeline outputs |
| Table 1: 3CosAdd vs 3CosMul (Tanya) | `scripts/scoring/` (to come) | `results/scoring/add_vs_mul_layer8.csv` | — |
| Table 2: where the regular step lands | `scripts/paper/reproduce.py` (`table2`) | `outputs/past_tense/tables/t3_nearest_neighbours.csv` | seconds |
| Reproduction of Gauthier et al. | `scripts/feasibility/build_notebook.py` | `outputs/feasibility/tables/table2_fig3_reproduction.csv`, `table3_*`, `table4_*` | seconds |
| Errors ending in [t]/[d], base + [t]/[d] | `scripts/past_tense/03_summarize.py`, `08_vocab_availability.py` | `outputs/past_tense/tables/t4_overreg_proxy.csv`, `outputs/final/tables/t8_*` | seconds |
| Probe seeds, last-third pooling | `scripts/past_tense/09_seed_probes.py`, `10_final_frames_pooling.py` | `outputs/final/tables/t9_seed_variability.csv`, `t10_final_frames_pooling.csv` | GPU, about 1 h per seed, 15 min for pooling |
| Regular-ending false friends | `scripts/false_friends/regular_endings/00`–`05` | `outputs/false_friends/regular_endings/ff_*.csv` | about 1 min (CPU) |
| Every number in the text | `paper/numbers.csv` (built by `scripts/paper/build_numbers_csv.py`) | checked by `reproduce_paper.ipynb` | — |

[`results/README.md`](results/README.md) lists the committed inputs: the three probe checkpoints and the reviewed false-friend item list.

## 4. Full reproduction from raw audio (route B)

**Hardware.** NVIDIA GPU with 12 GB or more, 32 GB RAM, and about 115 GB of free disk per layer (about 620 GB for all 12 layers). Our runs used an RTX 3080 Ti under Windows 10.

**Environment.** `conda env create -f environment.yml` makes the `morph2vec` environment (Python 3.11). It pins the versions behind the paper, including the CUDA 12.8 build of PyTorch and the spaCy model `en_core_web_trf`. `requirements-lock.txt` lists every package version. Environment variables and VS Code setup: [Project_Feasibility.md §5](CAS784/Project_Feasibility/Project_Feasibility.md#5-setup-environment-vs-code-machine). Run every command from the repository root.

**Downloads.** The runner fetches these itself:

| What | Size | From |
|---|---|---|
| LibriSpeech `train-clean-100` | 5.95 GB | openslr.org/12 |
| LibriSpeech `test-clean` (smoke test) | 0.32 GB | openslr.org/12 |
| Montreal Forced Aligner word and phone alignments (Lugosch, 2019) | 0.58 GB | zenodo.org/records/2619474 |
| `facebook/wav2vec2-base` | 0.71 GB | Hugging Face (automatic) |

**Commands, in order.** They are the same in bash and PowerShell. Runtimes are from our run logs ([`outputs/past_tense/run_log.md`](outputs/past_tense/run_log.md), [`outputs/final/run_log.md`](outputs/final/run_log.md)).

```bash
# optional: keep a fast-disk copy of the 52 GB hidden states (bash: export MORPH2VEC_HOT_DIR=/fast/disk)
#   PowerShell: $env:MORPH2VEC_HOT_DIR = "F:/morph2vec_hot"
python scripts/run_pipeline.py --split test-clean --layers 8 --smoke                # smoke test (probe trained on 1,000 frames): 33 min after the downloads, about 10 GB of disk
python scripts/run_pipeline.py --split train-clean-100 --layers 8 --hot-dir F:/morph2vec_hot   # 8-9 h; resumes after a failure

# the October tables (Figure 2, the reproduction): checks, per-trial export, the verb-pair sheet, the notebook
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

# optional checks (GPU): two more probe seeds, last-third pooling
python scripts/past_tense/09_seed_probes.py --seeds 1 2                             # about 1 h 15 min per seed
python scripts/past_tense/10_final_frames_pooling.py                                # 15 min

# figures, then the check of every number
python scripts/paper/make_paper_figs.py
python scripts/paper/build_reproduce_notebook.py --execute
```

The layer sweep (Figure 1, Table 1) comes from Tanya's code; its commands will be in `scripts/layers/README.md` and `scripts/scoring/README.md`. Figure 4 uses a probe trained on test-clean, not the train-clean-100 probe behind the other results, and type-level scoring; `scripts/false_friends/ablaut/README.md` explains both and what reproduces. The sweep needs every layer's hidden states and one probe per layer (`run_pipeline.py --layers` with a range; about 3.5 h per layer).

**Expected results.** Route B overwrites the committed per-trial results and tables in `outputs/`, so `git diff --stat outputs/` shows what your run changed, and `reproduce_paper.ipynb` then checks the paper's numbers against your tables. A retrained probe will differ a little from ours, because the paper's probe was trained before the train/eval split was seeded; `results/probes/seed42/` is the exact probe. Across our three probes, regular-to-regular top-1 is 78–80% and the regular step's gain is 28–32 points.

## 5. Manual steps and decisions

- **Verb classes are automatic** (`auto_class` in `scripts/feasibility/common.py`) and were not checked by hand. Of 949 base–past pairs, 64 are excluded: 50 that the rules flag for a human check (modals, *lay/lie*, *meant*, *dealt*, …) and 14 on the original authors' exclusion list. See `outputs/past_tense/tables/vbd_classes.csv`, column `exclude_reason`.
- **The regular-ending false-friend items were filtered by hand.** The rules are in `scripts/false_friends/regular_endings/ff_items.py`, and every dropped candidate has a reason. The reviewed list is `results/false_friends/ff_items.csv`; the scripts check the generated list against it.
- **The word probe was retrained**, because the original weights were not released. We used the hyperparameters in the original code (`conf/model/ffff_32.yaml`). The paper's probe is `results/probes/seed42/` (step 3,200), and seeds 1 and 2 are the robustness check.
- **Homophones count as errors** (*new* for *knew*). A lenient score is computed afterwards and changes top-1 by at most 0.8 points.
- **Judgments in the text**: the six example verbs of Table 2, and the classification of the 52 regularization-like misses ([`docs/discrepancies.md`](docs/discrepancies.md), D2).
- **Results computed on another machine or split**: Tanya's layer sweep and 3CosMul (her fork and hardware; one probe per layer), and Nigel's vowel-change false friends (a probe trained on `test-clean`; the committed ranks use Bart's test-clean probe until Nigel's is committed, so Figure 4's four median ranks are not yet checked).
- **Open discrepancies** between the draft and the data are listed in [`docs/discrepancies.md`](docs/discrepancies.md), with how each was resolved.

## 6. Repository layout

- **`reproduce_paper.ipynb`**: route A, from the committed results to every figure, table and number.
- **`paper/`**: the paper's figures, `numbers.csv` and `revision_notes.md` (the changes after peer review).
- **`results/`**: small committed inputs: the probe checkpoints and the reviewed false-friend items.
- **`scripts/`**: the pipeline runner and summary script, and
  - `past_tense/` (01–10), `false_friends/regular_endings/` (00–06), `paper/` (figures, notebook, numbers, bundle);
  - `feasibility/` (the Milestone 3 notebook's helpers);
  - `layers/`, `scoring/`, `false_friends/ablaut/` (for Tanya's and Nigel's code).
- **`src/`**: the probe model, datasets, state-space and analogy code (from the original repository, with fixes).
- **`notebooks/`**: pipeline stages run by the runner (`preprocessing/`, `analogy/`), `past_tense/run_past_tense.ipynb`, and the Milestone 3 notebook (`feasibility/`).
- **`conf/`**: Hydra configs (`model/ffff_32.yaml` is the probe).
- **`outputs/`**: run outputs. Only the summary tables, the trial-level results and the run logs are committed: `feasibility/` (October runs), `past_tense/` (the past-tense run), `final/` (final-paper analyses and run log), `false_friends/`.
- **`docs/`**: the inventory, the layer-8 reconciliation, the discrepancies, the restructuring plan and the AI-use log.
- **`archive/`**: files the pipeline no longer uses, kept for the record ([`archive/README.md`](archive/README.md)).
- **`CAS784/Project_Feasibility/Project_Feasibility.md`**: setup, downloads, disk use and every bug fixed.

## 7. Troubleshooting

- **Out of memory in preprocessing or hidden-state extraction**: fixed by a streaming HDF5 writer and compact indices. If it still happens, close other programs; 32 GB RAM is the minimum we tested.
- **Slow analogies on consumer GPUs**: float64 is very slow on GeForce cards, so the analogy code uses float32.
- **HDF5 file locking on Windows**: the scripts set `HDF5_USE_FILE_LOCKING=FALSE` themselves.
- **A small C: drive**: keep the conda environments, the package cache and the Hugging Face cache on another drive (Project_Feasibility.md §5).
- **The PC sleeps during long runs**: Windows pauses GPU jobs when it sleeps. Our long jobs requested a keep-awake state.

More in [Project_Feasibility.md §14](CAS784/Project_Feasibility/Project_Feasibility.md#14-troubleshooting-notes).

## 8. Credits, license and AI use

- **Original code**: Gauthier, Breiss, Leonard & Chang (2025), MIT License ([`LICENSE`](LICENSE), copyright Jon Gauthier). Our changes are under the same license.
- **Data**: LibriSpeech (Panayotov et al., 2015, CC BY 4.0), alignments by Lugosch (2019), `facebook/wav2vec2-base` (Baevski et al., 2020).
- **Team contributions**: [`CONTRIBUTIONS.md`](CONTRIBUTIONS.md).
- **AI use**: Claude Code (Anthropic) wrote much of the code, the analysis scripts and the documentation, under Bart's direction and review. Every session is logged in [`docs/ai_use_log.md`](docs/ai_use_log.md), and every command it ran is in `outputs/final/run_log.md`. The paper's Acknowledgments describe AI use in full.
## Setup

You need a conda environment `morph2vec` (Python 3.11) built from `environment.yml` + `requirements.txt`, with a CUDA build of PyTorch. The exact steps and the environment variables to set are in [Project_Feasibility.md §5](CAS784/Project_Feasibility/Project_Feasibility.md#5-setup-environment-vs-code-machine). Run everything from the repo root.

## Running the pipeline

One command downloads LibriSpeech and the alignments, extracts the hidden states, trains the word probe, and runs the analogy experiments. It resumes after a failure:

```powershell
python scripts/run_pipeline.py --split train-clean-100 --layers 8 --hot-dir F:/morph2vec_hot
```

About 8–9 h and about 115 GB of disk for one layer; options are in §6 of Project_Feasibility.md. Quick result tables:

```powershell
python scripts/summarize_analogy_results.py --dataset librispeech-train-clean-100 --layer 8
```

## Feasibility notebook (Milestone 3)

[`notebooks/feasibility/feasibility_demo.ipynb`](notebooks/feasibility/feasibility_demo.ipynb) is saved with its outputs, so it can be read on GitHub as is. It covers:
- the reproduction of the paper's Figs. 3–4;
- the baselines;
- the past-tense pilot;
- what we learned.

It reads only the small files in `outputs/feasibility/data/` and runs in under a minute without a GPU. To regenerate everything from the pipeline outputs:

```powershell
python scripts/feasibility/01_inventory_and_checks.py      # sanity checks  -> outputs/feasibility/checks/
python scripts/feasibility/02_export_compact_data.py       # compact data   -> outputs/feasibility/data/
python scripts/feasibility/03_prepare_theory_materials.py  # annotation sheets -> outputs/feasibility/theory/
python scripts/feasibility/build_notebook.py --execute     # rebuild + run the notebook
```

`scripts/feasibility/build_notebook.py` is the source of the notebook, so edit cells there rather than in the `.ipynb`.

**Running from the share bundle** (no pipeline outputs needed):
1. Unpack the bundle; it mirrors the repo layout.
2. Set `MORPH2VEC_ROOT` to the unpacked folder.
3. Run the last command above, or open the notebook in Jupyter.

`outputs/` and `data/` are gitignored. Figures and tables are written to `outputs/feasibility/figures/` and `tables/`.

## Past tense across layers

`scripts/layers/compare_layers.py` runs the past-tense analysis of the feasibility notebook (Part 4) on every wav2vec2-base layer. It uses the notebook's own code: Figure 6's [t] / [d] / [ɪd] grid, and Figure 7's regular vs. irregular past against plural -s, 3sg -s and the random-pair control.

It needs the analogy results of the layers: `outputs/analogy/runs*/…/w2v2_<layer>/…/experiment_results.csv`, plus `outputs/analogy/inputs/`. Produce them with `scripts/run_pipeline.py --layers 0-11`.

Then open **`notebooks/layers/past_tense_layers.ipynb`** and run it top to bottom; it takes about a minute, CPU only. Each step has a description: the data checks, a sanity check of our layer 8 against the feasibility run, the main figure, the best layer, the [t]/[d]/[ɪd] transfer, and the verbs that fail. The same analysis also runs without Jupyter: `python scripts/layers/compare_layers.py`.

It needs only pandas, numpy, matplotlib and seaborn. The output in `outputs/feasibility/layers/` is small and meant to be committed:
- `tables/layers_conditions.csv`, `tables/layers_allomorph_grid.csv`: mean rank and top-1 accuracy, with 95% item-bootstrap CIs, per layer and model.
- `tables/layers_best.csv`: the best layer per condition.
- `tables/layers_per_verb.csv.gz`: per-verb ranks.
- `tables/layer8_vs_feasibility.csv`: this run's layer 8 next to the feasibility demo's layer-8 results.
- `figures/`: the plots.

## Repository map

- **`scripts/`**: pipeline runner, summary script, and `feasibility/` (the notebook's helpers and export scripts).
- **`src/`**: probe model, datasets, state-space and analogy code.
- **`notebooks/`**:
  - `preprocessing/`, `analogy/`: pipeline stages run by the runner;
  - `feasibility/`: the Milestone 3 notebook.
- **`summary_notebooks/`**: the authors' figure notebooks. They are not adapted to our setup; they need 12 layers and WorldLex frequencies.
- **`conf/`**: Hydra configs (`model/ffff_32.yaml` is the paper's probe).
- **`CONTRIBUTIONS.md`**: the group's contribution log.
