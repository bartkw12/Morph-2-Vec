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
