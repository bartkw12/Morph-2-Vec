# Run log: final paper (Milestone 9)

Every command run for the final paper, with local start and end times (Eastern). Python is the `morph2vec` conda env, `F:\conda\envs\morph2vec\python.exe`, called without activating the env. Plan: `final_paper_claude_code_handoff.md`, including its §13 amendments.

## Baseline

- 2026-12-08 11:02:39. Branch `final-paper` created from `main` at `f623c28`. `main` is level with `origin/main`.
- Untracked before this work, left untouched: `final_paper_claude_code_handoff.md` (§13 appended on 12-08, just before Phase 0, after the code review) and `final_paper_handoff_package/`.

## Commands

| # | Start | End | Command | Outcome |
|---|---|---|---|---|
| 1 | 12-08 11:02:39 | 12-08 11:02:40 | `git checkout -b final-paper`; `git log --oneline -5`; `git status --short`; `git remote -v` | branch created at f623c28; only the handoff and the package are untracked |
| 2 | 12-08 11:02:41 | 12-08 11:02:50 | `git rev-list --left-right --count origin/main...main`; `git status --ignored --short` | 0/0, nothing unpushed; ignored items listed in docs/final_inventory.md §1 |
| 3 | 12-08 11:03:00 | 12-08 11:03:13 | PowerShell: `Get-ChildItem -Recurse` size per `outputs/*` and `data/`, `git ls-files` count per folder | sizes in docs/final_inventory.md §2 |
| 4 | 12-08 11:03:15 | 12-08 11:03:30 | PowerShell: file listings of `outputs/{hidden_states,analogy/runs*,state_space_specs,preprocessed_data,pos_counts,logs,preprocessing}` and `F:\morph2vec_hot` | docs/final_inventory.md §3 |
| 5 | 12-08 11:03:40 | 12-08 11:04:10 | `python -I <scratchpad>/p0_models.py <repo>` (read-only: trainer_state.json, config.json and .hydra overrides of both probes; npy headers; torch/CUDA versions) | train-clean-100 best checkpoint-3200, eval mAP 0.8323; test-clean best checkpoint-5200, eval mAP 0.6842; token means (334008, 32) |
| 6 | 12-08 11:04:41 | 12-08 11:04:49 | `python -m pip freeze > docs/env_snapshot/pip_freeze.txt`; `%USERPROFILE%\miniconda3\Scripts\conda.exe list -p F:\conda\envs\morph2vec --export > docs/env_snapshot/conda_list_export.txt` | 220 and 242 lines; §7.1 versions confirmed |
| 7 | 12-08 11:05:05 | 12-08 11:05:06 | `Get-PSDrive -PSProvider FileSystem` | free space in docs/final_inventory.md §4 |
| 8 | 12-08 11:23:41 | 12-08 11:23:46 | `python scripts/past_tense/03_summarize.py --runs-root outputs/past_tense/runs --out-dir <scratchpad>/rt03 --run-log outputs/final/run_log.md` | 36,304 trials (Wav2Vec, Word); tables t1-t6, sanity_checks. Regression test of the new --out-dir: all 8 tables byte-identical to outputs/past_tense/tables |
| 9 | 12-08 11:24:09 | 12-08 11:24:13 | `python scripts/past_tense/03_summarize.py --runs-root outputs/past_tense/runs --out-dir outputs/final/regression/midpoint --run-log outputs/final/run_log.md` | 36,304 trials (Wav2Vec, Word); tables t1-t6, sanity_checks (input for the 07 regression test) |
| 10 | 12-08 11:24:16 | 12-08 11:24:51 | `python scripts/past_tense/07_zero_offset_control.py --model word --out-dir outputs/final/regression/midpoint --run-log outputs/final/run_log.md` | t7_zero_offset_per_verb_word.csv (885 target pairs) and t7_zero_offset.csv. Regression test: per-verb Word table byte-identical to the committed one |
| 11 | 12-08 11:29:49 | 12-08 11:29:51 | `python scripts/past_tense/08_vocab_availability.py` | t8_vocab_availability.csv (392 rows) and _summary.csv; base + t/d shares equal t4; 29 of 98 irregular targets have a pronunciation match. Superseded by row 13 (t/d-ending shares added) |
| 12 | 12-08 11:35:59 | 12-08 11:36:01 | `python scripts/past_tense/08_vocab_availability.py` | t8_vocab_availability.csv (392 rows) and _summary.csv; base + t/d shares equal t4; 29 of 98 irregular targets have a pronunciation match. Console output cut short by a pipe; rerun as row 13, same tables |
| 13 | 12-08 11:36:11 | 12-08 11:36:13 | `python scripts/past_tense/08_vocab_availability.py` | t8_vocab_availability.csv (392 rows) and _summary.csv; base + t/d shares equal t4; 29 of 98 irregular targets have a pronunciation match |
| 14 | 12-08 11:30:05 | 12-08 11:30:08 | `python -I <scratchpad>/inspect_t8.py <repo>` (read-only: t8 per-verb misses, label_pron token cap) | label_pron.n_tokens is capped at 100 per word (2.9% of types at the cap); Word reg -> vowel change: 52 of 859 misses are base + t/d, 43 of them spelled as regularizations |
| 15 | 12-08 11:31:20 | 12-08 11:31:26 | `python -I <scratchpad>/inspect_52.py <repo>` (read-only: vbd_trials.parquet, results_*.parquet) | 960 = 1,000 - 40 and 947 = 1,000 - 53 trials with an authors-excluded base; no subset reproduces Table 1 or the text; see docs/layer8_reconciliation.md |
| 16 | 12-08 11:32:51 | 12-08 11:32:53 | `python scripts/layers/compare_with_main_run.py --self-test` | passed: a sweep shifted by one layer is flagged OFF-BY-ONE in all four Figure 2 cells, an aligned sweep is not |
| 17 | 12-08 11:33:40 | 12-08 11:33:44 | `python -I <scratchpad>/inspect_52b.py <repo>` (read-only) | both spaces use the same 2,000 layer-8 trials (pair by pair) |
| 18 | 12-08 11:35:20 | 12-08 11:35:23 | `python -I <scratchpad>/inspect_t8s.py <repo>` (read-only: t8 summary cells for paper/revision_notes.md) | values quoted in paper/revision_notes.md section 5.1 |
| 19 | 12-08 11:42:40 | 12-08 11:42:42 | `python -I <scratchpad>/inspect_ffwork.py final_paper_handoff_package/handoff/final_paper outputs/past_tense_ff/work/spans.npy` (read-only) | packaged ff_work: token_label int32 (334,008), spans int64 (334,008, 2), labels.json 32,046 labels; outputs/past_tense_ff/work/spans.npy equals the package copy |
| 20 | 12-08 11:43:32 | 12-08 11:43:49 | `python scripts/false_friends/regular_endings/00_token_index.py --check final_paper_handoff_package/handoff/final_paper/ff_work` | labels.json, token_label.npy, spans.npy rebuilt from the analogy spec; all three equal the packaged copies |
| 21 | 12-08 11:43:56 | 12-08 11:44:09 | `python scripts/false_friends/regular_endings/0{2,3,4,5}_*.py --token-means outputs/past_tense_ff/work/word_token_means.npy --reference outputs/past_tense_ff` | first run (CRLF output): all five CSVs equal the reference; superseded by row 23 |
| 22 | 12-08 11:44:15 | 12-08 11:44:17 | `python -I <scratchpad>/cmp_ff.py outputs/false_friends/regular_endings outputs/past_tense_ff` (read-only) | 3 CSVs identical after LF normalisation; ff_offset_alignment (402 of 834 lines) and ff_homophones (5 of 7) differ only in the 16th significant digit |
| 23 | 12-08 11:44:35 | 12-08 11:44:51 | same as row 21 with LF output, plus `06_fig_slide.py` | Phase 1 acceptance: the rules give exactly the reviewed ff_items list (121 pairs, 46 kept) and the same no-step ranks; ff_items, ff_summary, ff_cross_endings byte-identical to the cloud session's; ff_offset_alignment and ff_homophones equal to max abs diff 4.4e-16 (floating-point summation order, Linux vs Windows); slide pair counts 9/33/4 as in the original. 01_token_means not yet rerun (needs ~1 GB RAM; waits for the seed training) |
| 24 | 12-08 11:46:50 | 12-08 11:46:54 | `python scripts/past_tense/03_summarize.py --runs-root outputs/final/regression/wordonly/runs --out-dir outputs/final/regression/wordonly --run-log outputs/final/run_log.md` | 18,152 trials (Word); tables t1-t6, sanity_checks |
| 25 | 12-08 11:45:58 | 12-08 11:46:02 | `python scripts/paper/make_paper_figs.py` | paper/figures: fig2_same_class_top1, fig3_regular_step_to_irregular (+ 2 extras); values match the paper's Figures 2 and 3; font Times New Roman (Liberation Serif not installed here) |
| 26 | 12-08 11:46:30 | 12-08 11:46:31 | copy `outputs/past_tense/runs/word/{experiment_results.csv,experiments.json}` to `outputs/final/regression/wordonly/runs/word/` | input for the word-only test of 03 |
| 27 | 12-08 11:47:20 | 12-08 11:47:23 | `python -I <scratchpad>/cmp_wordonly.py <repo>` (read-only) | 03 on a word-only runs folder: t1-t6 identical to the committed Word rows (the path the seed and pooling summaries take) |
