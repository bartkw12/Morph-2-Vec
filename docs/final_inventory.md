# Phase 0 inventory (final paper), Tue 8 Dec 2026

Read-only inventory before any change for the final paper (handoff §3, amended in §13). Everything here was measured on Bart's PC on 2026-12-08 between 11:02 and 11:05. Commands are in `outputs/final/run_log.md`.

## 1. Git

- Branch `final-paper`, created from `main` at `f623c28` ("New run for midpoint check in results."). `main`, `origin/main` and `origin/midpoint-past-tense` all point to this commit, so nothing is unpushed.
- Remote: `origin https://github.com/bartkw12/Morph-2-Vec.git`. **Whether the repository is public is not known here.** Bart should confirm it before anything from the handoff package is committed (amendment C6).
- Last 5 commits:
  - `f623c28` New run for midpoint check in results.
  - `2a517c3` past tense: MIDPOINT_RESULTS.md, run log and contribution log
  - `32029a6` past tense: verified obstacle numbers and annotation pre-fill
  - `04609c6` past tense: midpoint results, zero-offset control and slide figures
  - `921d2e4` past tense: midpoint analogy notebook and launcher
- No tracked file is modified. Untracked files: `final_paper_claude_code_handoff.md` (the handoff, now with §13 amendments) and `final_paper_handoff_package/`.
- Present but ignored, worth noting:
  - `outputs/past_tense_ff/` (Bart's 3 Dec regular-ending false-friend work)
  - every `*.parquet` in `outputs/feasibility/data/` and `outputs/past_tense/data/` (amendment A2)
  - the past-tense raw runs `outputs/past_tense/runs*/`
  - the root logs and `feasibility_demo_plan.md`
  - the package's CSVs and PNG (ignored by `*.csv` / `*.png`)

## 2. `outputs/` and `data/`

| Folder | Files | Size | Tracked files |
|---|---:|---:|---:|
| `outputs/analogy` | 148 | 0.22 GB | 0 |
| `outputs/equivalence_datasets` | 10 | 0.35 GB | 0 |
| `outputs/feasibility` | 41 | 0.01 GB | 36 |
| `outputs/hidden_states` | 10 | 54.7 GB | 0 |
| `outputs/logs` | 6 | 0.01 GB | 0 |
| `outputs/models` | 78 | 0.004 GB | 0 |
| `outputs/model_embeddings` | 10 | 2.27 GB | 0 |
| `outputs/past_tense` | 112 | 0.014 GB | 30 |
| `outputs/past_tense_ff` | 19 | 0.045 GB | 0 |
| `outputs/pos_counts` | 4 | 0.001 GB | 0 |
| `outputs/preprocessed_data` | 81 | 34.7 GB | 0 |
| `outputs/preprocessing` | 2 | 0.003 GB | 0 |
| `outputs/state_space_specs` | 10 | 0.96 GB | 0 |
| `outputs/tmp` | 0 | 0 | 0 |
| `data/` (LibriSpeech, alignments) | 324,167 | 21.4 GB | 0 |

Only layer 8 exists, for both splits. No other layer's hidden states are on this PC, so Tanya's layer sweep (Figure 1) cannot be rerun here without about 620 GB of extraction.

## 3. Inputs that decide what is feasible

| Item | Path | Size / content | Status |
|---|---|---|---|
| Layer-8 hidden states, train-clean-100 | `outputs/hidden_states/w2v2_8/librispeech-train-clean-100.h5` (+ `.done`, 2026-10-17) | 51.9 GB | present |
| SSD copy | `F:\morph2vec_hot\outputs\hidden_states\w2v2_8\librispeech-train-clean-100.h5` | 51.9 GB | present (training used this path) |
| Layer-8 hidden states, test-clean | `outputs/hidden_states/w2v2_8/librispeech-test-clean.h5`, also on `F:\morph2vec_hot` | 2.8 GB | present |
| Probe, train-clean-100 | `outputs/models/librispeech-train-clean-100/w2v2_8/ffff_32/word_broad_10frames_fixedlen25/checkpoint-{3000..3800}` | best `checkpoint-3200`: eval loss 0.05638, eval mAP **0.8323** (max 0.8363), last step 3,800; `pytorch_model.bin` 100 KB; `config.json`: input 768, output 32, `num_layers` 0, 11,512 classes | present, matches the paper (step 3,200, mAP 0.83) |
| Probe, test-clean | `outputs/models/librispeech-test-clean/.../checkpoint-{5000..5800}` | best `checkpoint-5200`: eval loss 0.07883, eval mAP 0.6842; 1,259 classes; a full run, not the smoke run | present. **Unknown whether Nigel's Figure 4 used this probe or one trained on his machine**; ask Nigel |
| Frame embeddings, train-clean-100 | `outputs/model_embeddings/librispeech-train-clean-100/w2v2_8/ffff_32/word_broad_10frames_fixedlen25/librispeech-train-clean-100.npy` | (18,087,600, 32) float32, 2.16 GB | present |
| Frame embeddings, test-clean | `outputs/model_embeddings/librispeech-test-clean/.../librispeech-test-clean.npy` (+ `.done`) | (970,953, 32) float32, 0.12 GB | present |
| Equivalence datasets | `outputs/equivalence_datasets/librispeech-{train-clean-100,test-clean}/w2v2/word_broad_10frames_fixedlen25/equivalence.pkl` (+ `.done`) | 0.33 GB / 0.02 GB | present |
| Preprocessed audio | `outputs/preprocessed_data/librispeech-{train-clean-100,test-clean}` (+ `.done`) | 34.7 GB total | present |
| State-space specs | `outputs/state_space_specs/.../w2v2_8/state_space_specs.h5` | 926 MB / 54 MB | present |
| Analogy inputs, train-clean-100 | `outputs/analogy/inputs/librispeech-train-clean-100/w2v2/` (+ `w2v2.done`) | `state_space_spec.h5` 95.9 MB (the 334,008-token subsample), `all_cross_instances.parquet` 64.8 MB, `false_friends.csv`, `inflection_*.parquet`, `most_common_allomorphs.csv` | present |
| Analogy inputs, test-clean | `outputs/analogy/inputs/librispeech-test-clean/w2v2/` (+ `.done`) | `state_space_spec.h5` 9.5 MB etc. | present |
| October runs, Word (probe) | `outputs/analogy/runs/librispeech-train-clean-100/w2v2_8/ffff_32/word_broad_10frames_fixedlen25/librispeech-train-clean-100/experiment_results.csv` (+ `.done`, 2026-10-17 22:03) | 15.9 MB | present |
| October runs, Wav2Vec (raw) | `outputs/analogy/runs_id/librispeech-train-clean-100/w2v2_8/experiment_results.csv` (+ `.done`, 2026-10-18 10:28; 120 partial files) | 15.9 MB | present |
| Test-clean runs | `outputs/analogy/runs/librispeech-test-clean/...` and `runs_id/librispeech-test-clean/...` (+ `.done`) | 2.8 MB each | present |
| Midpoint runs (Nov 4) | `outputs/past_tense/runs/{word,wav2vec}/experiment_results.csv` (+ 20 partial files each) | 2.6 MB each | present (ignored by `outputs/past_tense/runs*/`) |
| Dry runs | `outputs/past_tense/runs_dryrun/`, `runs_dryrun2/` | small | present, not needed |
| Trial-level parquets | `outputs/feasibility/data/{results_word,results_wav2vec,vbd_trials,fc_trials,pairs_vbd}.parquet` | 3.3, 3.2, 0.24, 0.80, 0.06 MB | present, **untracked** (A2) |
| Midpoint trial data | `outputs/past_tense/data/{trials,label_pron}.parquet` | 0.86, 0.56 MB | present, **untracked** (A2) |
| Word token means | `outputs/past_tense_ff/work/word_token_means.npy` | (334,008, 32) float32, 42.8 MB | present |
| Token spans | `outputs/past_tense_ff/work/spans.npy` | (334,008, 2) int64; identical to the package copy | present |
| `labels.json`, `token_label.npy` | only in `final_paper_handoff_package/handoff/final_paper/ff_work/` | 0.37 MB, 1.3 MB | to regenerate from the spec (A6c) |
| False-friend outputs | `outputs/past_tense_ff/{ff_*.csv, fig_false_friends_slide.*, FALSE_FRIENDS_RESULTS.md, scripts/}` | byte-identical to the package's `false_friends/` (checked by hash) | present |
| POS counts | `outputs/pos_counts/librispeech-{train-clean-100,test-clean}.pkl` | 0.75 / 0.18 MB | present |
| Pipeline logs | `outputs/logs/{smoke_test-clean, full_test-clean, data_train-clean-100, main_train-clean-100_L8*}.log` | — | present |

## 4. Free disk space

| Drive | Free | Total |
|---|---:|---:|
| C: | 302 GB | 931 GB |
| D: | 0 GB | 2 GB |
| E: | 3 GB | 117 GB |
| F: (SSD, `morph2vec_hot`, conda env) | 175 GB | 360 GB |
| G: | 431 GB | 1,863 GB |
| H: | 53 GB | 1,863 GB |
| I: (repo) | 3,514 GB | 9,314 GB |

## 5. Environment

- `F:\conda\envs\morph2vec`: Python 3.11.17. GPU: NVIDIA GeForce RTX 3080 Ti, 12 GB, driver 621.24; `torch.cuda.is_available()` is True.
- The conda executable is `%USERPROFILE%\miniconda3\Scripts\conda.exe` (conda 26.1.1). It is not on PATH; the env is used by calling its `python.exe` directly.
- Snapshots: `docs/env_snapshot/pip_freeze.txt` (220 lines) and `docs/env_snapshot/conda_list_export.txt` (242 lines).
- All versions pinned in handoff §7.1 match `pip freeze`: torch 2.11.0+cu128, torchaudio 2.11.0+cu128, transformers 4.49.0, datasets 3.6.0, accelerate 1.15.0, pandas 2.3.3, numpy 2.4.6, spaCy 3.8.16, h5py 3.16.0, tables 3.11.1, hydra-core 1.3.7, papermill 2.7.0, lemminflect 0.2.3, librosa 0.11.0, scikit-learn 1.9.1, scipy 1.17.1.
- `en_core_web_trf` is installed from `https://github.com/explosion/spacy-models/releases/download/en_core_web_trf-3.8.0/en_core_web_trf-3.8.0-py3-none-any.whl` (pip freeze also records its sha256).
- Versions for `requirements-cpu.txt`: matplotlib 3.11.2, pyarrow 26.0.0, seaborn 0.13.2, jupyter 1.1.1, nbconvert 7.17.2, notebook 7.6.3, ipykernel 7.4.0.

## 6. What is feasible

| Phase | Feasible? | Needs |
|---|---|---|
| 1. Port the regular-ending false-friend scripts | Yes, CPU | All inputs present. `labels.json` and `token_label.npy` are rebuilt from the spec (A6c) |
| 5.1 Vocabulary availability | Yes, CPU, minutes | `trials.parquet`, `label_pron.parquet` |
| 5.2 Layer-8 reconciliation | Our side is done: the numbers are in `table9` (A8) | Tanya's per-layer table and an answer on one probe per layer |
| 5.3 / 5.4 Trial construction, probe | Yes; the facts are in handoff §13.2 | One last check of `prepare_inputs.ipynb` (row pairing) and the model class (`num_layers: 0`) |
| 5.5 Final-frames pooling | Yes, but a short **GPU** job after the A3/A4 code changes | Frame embeddings present; about 13 min for 20 Word-space experiments, plus the 07 rerun |
| 5.6 Vowel-change false friends on train-clean-100 | Yes, CPU, with `word_token_means.npy` | Bart's decision, and Nigel's rules or code |
| 6.1 Probe seeds 1 and 2 | Yes, **GPU**, about 1–1.5 h per seed | Hidden states (I: and F:), equivalence dataset and preprocessed data all present. The A3 path options must come first. About 2.2 GB of disk per seed (embeddings) |
| 6.2 Smoke test | Yes, in the Phase 7 fresh clone (A5) | Downloads test-clean and alignments (about 0.9 GB) |
| Figure 1 / Table 1 rerun | No, not here | Only layer 8 exists; this depends on Tanya's code and tables |
