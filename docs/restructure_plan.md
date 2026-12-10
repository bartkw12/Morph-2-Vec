# Restructure plan (Phase 4), for Bart's approval

Written 2026-12-09. Nothing listed here has been moved yet. The handoff (§7, amended by §13 C1) limits Phase 4 to two kinds of change:
- archiving files that the paper's pipeline clearly does not use, with `git mv` (nothing is deleted);
- additive changes.

Pipeline paths do not change.

**How "unused" was checked:**
- Every tracked text file, plus the handoff, was searched for each candidate's name.
- `git log` gives each file's origin.
- A mention in a historical document (the October feasibility report, the midpoint run log) counts as a mention, not a use. Those documents are not rewritten; they get a one-line pointer instead (B4).

## A. Moves to `archive/` (`git mv`, history kept)

| # | Old path | New path | Why | Evidence nothing uses it |
|---|---|---|---|---|
| A1 | `Snakefile` | `archive/Snakefile` | The original Snakemake + bash pipeline. Replaced by `scripts/run_pipeline.py`, and it does not run on Windows. | Mentioned only in docs and in `run_pipeline.py`'s docstring ("Replaces the bash-based Snakemake rules"). Never executed or imported. Origin: authors' init commit. |
| A2 | `workflows/librispeech/Snakefile` | `archive/workflows/librispeech/Snakefile` | The original download rules (wget/tar/ffmpeg). `run_pipeline.py` does the downloads now. | Mentioned only by A1, the docstring above, and the feasibility report. |
| A3 | `config.yaml` (repo root) | `archive/config.yaml` | Snakemake's model list for A1. It is **not** the Hydra config. | Every Hydra entry point uses `conf/config.yaml` (`config_path="conf"` or `"../conf"`). Only A1 reads the root file (`configfile:`). |
| A4 | `summary_notebooks/` (4 notebooks: `analogy v2`, `analogy v4`, `analogy v4 heldout`, `word_discrimination`) | `archive/summary_notebooks/` | The authors' figure notebooks. Not adapted to our setup: they need all 12 layers and WorldLex frequencies (README). | No code reads them. They are mentioned in the README, in docstrings of `run_pipeline.py` and `summarize_analogy_results.py` (updated in B1-B3), and in the feasibility report. |
| A5 | `notebooks/geometry/` (`analogy`, `analogy_dynamic`, `analogy_v2`) | `archive/notebooks/geometry/` | Exploratory PCA/geometry notebooks from the authors. Not pipeline steps. | Mentioned only by A1 and the feasibility report. |
| A6 | `notebooks/analogy/prepare_inputs_v3.ipynb`, `notebooks/analogy/run_v3.ipynb` | `archive/notebooks/analogy/` | Older versions. The pipeline runs `prepare_inputs.ipynb` and `run.ipynb`, which stay. | No mention anywhere. |
| A7 | `notebooks/word_discrimination.ipynb` | `archive/notebooks/word_discrimination.ipynb` | Word-recognition exploration (TIMIT), not used by the paper. | Mentioned only by A1 and the feasibility report. |
| A8 | `word_recognition.py` (repo root) | `archive/word_recognition.py` | A Hydra entry point for a word-recognition classifier, unused by this paper. | Nothing invokes it (only A1). `src/word_recognition.py`, which it imports, stays in `src/`. To run it again it would have to go back to the root, because it imports `src` relative to the root. |
| A9 | `midpoint_claude_code_handoff.md` | `archive/midpoint_claude_code_handoff.md` | The midpoint plan (4 Nov). Done; kept for the record. | Mentioned once in `outputs/past_tense/run_log.md`, a committed log that is not edited. The `archive/README.md` entry says where it went. |

`archive/README.md` (new) lists each item with its old path, its origin (authors' init commit or ours) and why it was archived.

## B. Text updates that go with the moves

| # | File | Change |
|---|---|---|
| B1 | `README.md` | Point the `summary_notebooks/` mention to `archive/summary_notebooks/`. The README is rewritten in Phase 6 anyway. |
| B2 | `scripts/run_pipeline.py` | Docstring only: `Snakefile`, `workflows/...` and `summary_notebooks/...` get the `archive/` prefix. No code changes. |
| B3 | `scripts/summarize_analogy_results.py` | Docstring only: `summary_notebooks/analogy v4.ipynb` → `archive/summary_notebooks/...`. |
| B4 | `CAS784/Project_Feasibility/Project_Feasibility.md` | One line at the top: "Paths as of October 2026; files no longer used by the pipeline were moved to `archive/` on <date> (see `archive/README.md`)." The body stays as written. |

## C. Kept in place (the handoff suggested moving them; here is why not)

| Item | Handoff said | Keep because |
|---|---|---|
| `CAS784/Project_Feasibility/` | Move to `docs/` | §13 C1: `scripts/feasibility/common.py` reads it (`FEASIBILITY_DOC`), and so do `05_obstacle_numbers.py`, the feasibility notebook and the README links. The README will link it. |
| `Project-Research-Paper_Morpho.pdf` (the original paper) | Replace with a link | `scripts/feasibility/common.py` reads it (`PAPER_PDF`). **Your call:** keep it, or archive it and change `common.py`. EMNLP papers in the ACL Anthology are normally CC BY 4.0, which allows redistribution with credit. Please check that before keeping it in a public repo. |
| `CONTRIBUTIONS.md` | Move to `docs/` | The README links it, and the committed `outputs/past_tense/MIDPOINT_RESULTS.md` names it at the root. The repo root is also where readers on GitHub look. Proposal: keep it at the root and add the new rows there (Phase 6). |
| `conf/recognition_model/`, `conf/dataset/timit_syllables.yaml` | (not mentioned) | `conf/config.yaml`'s `defaults:` list names them, so Hydra fails without them, even for the probe. |
| `src/` (all), `train_decoder.py`, `notebooks/preprocessing/`, `notebooks/analogy/{prepare_inputs,run}.ipynb`, `notebooks/past_tense/` | Leave | Used by the pipeline. |
| `notebooks/feasibility/feasibility_demo_submission.ipynb` | (not mentioned) | The version handed in for the feasibility milestone; a record. Its saved metadata contains local paths, and it is left as submitted. |
| `requirements.txt`, `environment.yml` | Rebuild (§7.1) | `environment.yml` installs from `requirements.txt`. §7.1 adds the pinned files without moving these. |

## D. Additive changes in Phase 4 (no moves; listed so the scope is clear)

1. **Paths (§7.2).** `scripts/feasibility/common.py` hard-codes `HIDDEN_STATES_SSD = F:/morph2vec_hot/...`.
   - It will read the `MORPH2VEC_HOT_DIR` environment variable instead, and fall back to the normal hidden-states path when the variable is not set. `07_zero_offset_control.py` already falls back that way.
   - On your PC, set `$env:MORPH2VEC_HOT_DIR = "F:/morph2vec_hot"` to keep using the SSD copy.
   - After this, the §7.2 grep finds only docstring examples (`--hot-dir F:/morph2vec_hot`, marked as examples) and saved notebook metadata.
2. **Environment (§7.1).** A pinned `environment.yml` rebuilt from the working env, `requirements-lock.txt` (from `pip freeze`), and `requirements-cpu.txt` for the notebook.
3. **`results/` (§7.3).**
   - Copies of the summary tables behind every figure and table.
   - The probe checkpoint (`pytorch_model.bin` + `config.json`, about 100 KB) for each of the three probes.
   - `ff_items.csv` (already there).
   - The list of excluded verb pairs.
   - `.gitignore` negations go at the end of the file (§13 A2).
4. **Placeholders (§8.2).** `scripts/layers/README.md`, `scripts/scoring/README.md` and `scripts/false_friends/ablaut/README.md` say exactly what Tanya and Nigel need to send.

## E. Checks after the moves

- `git status` shows only renames (R100) plus the B and D edits.
- Searching tracked files for each old path finds only historical mentions (the feasibility report, committed logs) and `archive/README.md`.
- `python scripts/run_pipeline.py --help` and `python -c "import scripts.feasibility.common"` still work.
- `03_summarize.py` on the word-only folder reproduces the committed Word tables (the same check as run-log row 27).
- `make_paper_figs.py` regenerates the figures, and they are identical.
- Each command goes into `outputs/final/run_log.md`.

## Decisions (Bart, 2026-12-09)

1. Moves A1-A9: approved, and done in commit e8c779d (run log 52-55).
2. The original paper's PDF stays at the root.
3. `CONTRIBUTIONS.md` stays at the root.

Done afterwards (run log 56-62):
- D1, paths: the `MORPH2VEC_HOT_DIR` environment variable.
- D2, environment: `environment.yml`, `requirements-lock.txt`, `requirements-cpu.txt`.
- D3, results: `results/probes/` and `results/README.md`.
- D4, placeholders: the READMEs for Tanya and Nigel.

Resolved in Phase 5 (2026-12-09):
- The trial-level data files are committed in place, unchanged, through `.gitignore` negations (Bart approved). `word_token_means.npy` (41 MB) goes in the results bundle (`scripts/paper/make_results_bundle.py`).
