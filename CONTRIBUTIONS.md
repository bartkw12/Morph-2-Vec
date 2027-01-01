# Contribution log: CAS 784, Group 3

**Members:** Bart (pipeline), Tanya (AI implementation), Nigel (linguistics theory).

As the course requires, this log records our meetings, who was present, and what each person did between meetings. Add a row as you go, with the newest entry at the bottom. Link to commits, files or documents where possible.

## Meetings

| Date | Present | Agenda / decisions | Action items (who) |
|---|---|---|---|
| 2026-11-02 (Mon) | Not recorded | Preparing the midpoint lab meeting of 2026-11-06 (Milestone 5). Decision: split the presentation between the three members | Bart: current evidence (past-tense results), obstacles and one question for advice; Tanya: alternative probe loss functions; Nigel: not recorded |
| 2026-12-07 (Mon) | Bart, Tanya, Nigel | The final paper: what to update, who updates what, and the last changes | Code added to the repository after the meeting: Nigel, the vowel-change false friends ([PR #1](https://github.com/bartkw12/Morph-2-Vec/pull/1)); Tanya, the layer sweep and 3CosMul ([PR #3](https://github.com/bartkw12/Morph-2-Vec/pull/3)) |

## Work between meetings

Tanya's and Nigel's rows were filled in at the end of the project from their commits, their pull requests and the "Author contributions" section of the [paper](paper/final_paper.pdf). Their dates are commit dates, so the work itself may have started earlier.

| Date(s) | Who | What | Output / evidence |
|---|---|---|---|
| 2026-10-15 | Bart | Environment setup (conda env on F:, VS Code). Code fixes for current libraries: Hydra defaults, `torch.load`, `datasets` 3.x, lazy Ray import, missing dependencies, POS-count script | Project_Feasibility.md §8.1 (#1–6, 10, 14); commits `d08ca1d`, `7939ccd`, `8c9ccff` |
| 2026-10-15 → 16 | Bart | Windows pipeline runner replacing the Snakefiles; smoke test on `test-clean` (5 failures fixed, then end to end) | `scripts/run_pipeline.py` (`c442f6f`); §9 run 1 |
| 2026-10-16 | Bart | Full probe trained and analyzed on `test-clean` (pipeline validation) | §9 run 2; §10.6 |
| 2026-10-16 → 17 | Bart | `train-clean-100` data preparation. Fixed out-of-memory errors in preprocessing and hidden-state extraction (streaming HDF5 writer, compact indices, GPU-memory release) | §9 run 3; §8 #5, #13, #20 (`f080cd1`, `bb2117b`) |
| 2026-10-17 → 18 | Bart | Main reproduction run, layer 8. Found and fixed the NaN eval-loss bug (#7), float64 analogy slowness (#8) and analogy-notebook memory/resume (#9) | §9 runs 4–6; commits `bab1d12`, `e9864e1`, `4e765e4` |
| 2026-10-18 | Bart | Results summary script; reproduction of Figs. 3–5; Project_Feasibility.md write-up | `scripts/summarize_analogy_results.py`; Project_Feasibility.md §10–13 |
| 2026-10-21 → 22 | Bart | Feasibility demo (Milestone 3):<br>• checks and inventory, including the ɪd label check;<br>• compact data export;<br>• annotation materials for the theory work (`outputs/feasibility/theory/`);<br>• feasibility notebook: reproduction figures, baselines and the past-tense pilot;<br>• README.<br>AI coding assistant (Claude Code) used for the code and drafts, reviewed by Bart. | `scripts/feasibility/`, `notebooks/feasibility/feasibility_demo.ipynb`, `README.md` |
| 2026-10-28 → 29 | Tanya | Layer sweep: the past-tense analysis on every layer 0–11, run on a GPU cluster (Figure 1):<br>• cluster job setup;<br>• comparison script and notebook, with figures and summary tables. | `scripts/layers/compare_layers.py`, `notebooks/layers/past_tense_layers.ipynb`, `outputs/feasibility/layers/`; commits `ba59510`, `68bf327`, `8f2fcdb` |
| 2026-11-03 | Tanya | Layer sweep: added the mean-rank analysis and the irregular past tense | `outputs/feasibility/layers/`; commits `791fa86`, `2758147` |
| 2026-11-04 | Bart | Midpoint past-tense run (Milestone 5):<br>• automatic verb classes (regular, semi-regular, devoicing, vowel change, suppletive);<br>• new analogy run: does the regular step transfer to each irregular class? (probe and raw wav2vec, 20 experiments);<br>• summaries, slide figures, zero-offset control, verified obstacle numbers;<br>• suggested annotations for the 151 non-regular pairs.<br>AI coding assistant (Claude Code) used for the code and drafts, reviewed by Bart. | `scripts/past_tense/`, `notebooks/past_tense/run_past_tense.ipynb`, `outputs/past_tense/MIDPOINT_RESULTS.md`; branch `midpoint-past-tense` |
| 2026-11-04 → 12 | Tanya | Second scoring rule (Table 1):<br>• 3CosMul as an option of the analogy code;<br>• 3CosAdd vs 3CosMul on layers 6–8, for raw wav2vec 2.0 and the word probe, with the 3CosMul runs on a Mac. | `src/analysis/analogy.py`, `scripts/mac/`, `outputs/feasibility/layers678_3cosadd_vs_3cosmul/`; commits `612f968`, `6e10556` |
| 2026-11-11 → 13 | Bart | Paper draft (the version sent for peer review): Abstract, Analogy test, Verb classes, the Results introduction, Reproduction, "The regular past is a shared step", "The regular step does not reach irregular verbs", "Where the regular step lands", Implementation notes; Figures 2 and 3, Table 2 | Overleaf (group project); `scripts/paper/make_paper_figs.py` |
| 2026-12-03 | Bart | Final-presentation slides; false friends for the regular endings (*coal : cold*): real-verb vs false-friend steps per ending, offset alignment, homophones (*missed* vs *mist*) | `scripts/false_friends/regular_endings/`, `outputs/false_friends/regular_endings/` |
| 2026-12-08 → 09 | Bart | Final paper and reproducible repository (Milestone 9), with Claude Code:<br>• moved the outside scripts into the repo and checked they reproduce their outputs;<br>• answers to the reviews: regularization availability, the layer-8 reconciliation, how a trial is built, the exact probe loss, two more probe seeds, last-third pooling;<br>• `revision_notes.md` and `docs/discrepancies.md`;<br>• cleaned the repository (archive, pinned environment, committed probe checkpoints);<br>• `reproduce_paper.ipynb`, which rebuilds the paper's results on a CPU, and `paper/numbers.csv`;<br>• the README.<br>Claude Code wrote code and drafts; Bart directed and reviewed them (`docs/ai_use_log.md`). | branch `final-paper`; `outputs/final/run_log.md` |
| 2026-12-11 | Nigel | Vowel-change (ablaut) false friends (Figure 4):<br>• code that finds the vowel-change pairs and false friends, builds the trials and ranks the targets;<br>• the analysis notebook;<br>• an exploratory notebook on past-tense offsets (not in the paper). | `src/analysis/ablaut.py`, `src/analysis/offsets.py`, `notebooks/geometry/`; commits `392c4dc`, `91c1bfe`, `e688a7b`; [PR #1](https://github.com/bartkw12/Morph-2-Vec/pull/1) |
| 2026-12-14 | Tanya | Repository work for the final paper:<br>• optional standardized vectors and a faster scorer, both off by default;<br>• the standardized-vector tests, kept but not in the paper;<br>• removed the cluster setup. | `tested_unreported_results/`, `src/analysis/analogy.py`; commits `39eca8d`, `3dde5d0`; [PR #3](https://github.com/bartkw12/Morph-2-Vec/pull/3) |
| Until 2026-12-18 | Nigel | Paper: framing and hypotheses; the Introduction, the Methods and Results for the vowel-change false friends, and the Discussion; revisions | [`paper/final_paper.pdf`](paper/final_paper.pdf) |
| Until 2026-12-18 | Tanya | Paper: the sections on the layer and scoring-rule results (Figure 1, Table 1); revisions | [`paper/final_paper.pdf`](paper/final_paper.pdf) |
