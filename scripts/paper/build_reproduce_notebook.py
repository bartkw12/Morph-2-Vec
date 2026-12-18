"""
Build reproduce_paper.ipynb (repo root) from the cell sources below. This file is the source of the notebook: edit
cells here, rebuild, and re-execute, rather than editing the .ipynb by hand. The work is done by
scripts/paper/reproduce.py; the notebook runs its steps in order and shows the results.

    python scripts/paper/build_reproduce_notebook.py            # write the (unexecuted) notebook
    python scripts/paper/build_reproduce_notebook.py --execute  # ... and run it in place with nbconvert (CPU)
"""
from argparse import ArgumentParser
from pathlib import Path
import subprocess
import sys

import nbformat as nbf

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT = REPO_ROOT / "reproduce_paper.ipynb"
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# Reproducing *Morph-2-Vec: Rule or Sound Pattern? Probing the English Past Tense in wav2vec 2.0*

**CAS 784, Group 3** (Bart Kowal, Nigel Flower, Tanya Djavaherpour). Route A: rebuild the paper's tables, figures and numbers **on a CPU, in about two minutes**, from the trial-level results committed to this repository.

What this notebook does, in order:
1. Reruns the summary scripts on the committed trial-level data (the analogy runs' per-trial results) and **compares every rebuilt table with the committed one**. They must match exactly.
2. Recomputes the Word-space no-step baseline from the token vectors in the results bundle (41 MB, one download; see the README). Without the bundle, it uses the committed table and says so.
3. Rebuilds Figures 2 and 3 and Table 2.
4. Shows the new analyses for the final paper (regularization availability, regular-ending false friends, probe seeds, last-third pooling).
5. Shows Figure 1 and Table 1 from Tanya's committed tables (recomputing Table 1's 3CosMul column from her per-trial results), and Figure 4 from Nigel's table.
6. **Checks every number in the paper** (`paper/numbers.csv`, 278 numbers) against the rebuilt tables, and stops with an error if any differs by more than rounding.

What it does not do: run the speech model, train the probe or run analogies. Those need a GPU and about 60 GB of intermediate files (route B in the README). Their outputs are the committed trial-level files read here.

**How to run.** From the repo root, in an environment made from `requirements-cpu.txt`:
`jupyter nbconvert --to notebook --execute reproduce_paper.ipynb --output reproduce_paper_run.ipynb`, or open it and *Run All*. Everything is written to `outputs/reproduce/` (not committed), which is emptied at the start of each run.
""")

code(r"""
import json, sys, time
from pathlib import Path

here = Path.cwd().resolve()
REPO = next(p for p in [here, *here.parents] if (p / "scripts/paper/reproduce.py").exists())
sys.path.insert(0, str(REPO / "scripts/paper"))

import pandas as pd
from IPython.display import Image, Markdown, display

import reproduce as RP

pd.set_option("display.max_rows", 400, "display.max_colwidth", 110, "display.width", 200, "display.precision", 3)
T0 = time.time()
R = RP.Reproduction()  # outputs/reproduce/
print(R.bundle_status())

def show_checks(*steps):
    c = R.checks_frame()
    c = c[c.step.str.startswith(steps)]
    display(c.style.hide(axis="index"))
    assert c["matches committed"].all(), "a rebuilt table differs from the committed one (see above)"

display(R.teammates().style.hide(axis="index"))
""")

# ------------------------------------------------------------------ 1
md(r"""
## 1. The past-tense run (Figure 3, Table 2 and most numbers in the text)

`scripts/past_tense/03_summarize.py` reads the per-trial results of both spaces (`outputs/past_tense/runs/{word,wav2vec}/experiment_results.csv`: 20 conditions × up to 1,000 trials, seed 42), the automatic verb classes (`outputs/past_tense/tables/vbd_classes.csv`) and each word's most common pronunciation (`outputs/past_tense/data/label_pron.parquet`). It writes the summary tables t1–t6. Top-1 accuracy is the share of trials whose correct past is the nearest token; the 95% CIs resample target verbs (2,000 resamples).
""")

code(r"""
R.midpoint()
show_checks("03_summarize")
t1 = pd.read_csv(R.pt / "tables/t1_transfer_summary.csv")
fig3 = t1[t1.experiment.str.startswith(("reg_to_", "random_to_"))]
fig3.pivot_table(index="experiment", columns="model", values="top1", sort=False).round(3)
""")

# ------------------------------------------------------------------ 2
md(r"""
## 2. The October runs (Figure 2 and the reproduction of Gauthier et al., 2025)

The same-class analogies of Figure 2 and the -s reproduction come from the full experiment list of the original authors, run in October with the same probe. The cell below recomputes the feasibility notebook's tables 2, 3, 4, 7 and 9 with the same code, from the committed per-trial files in `outputs/feasibility/data/`.
""")

code(r"""
R.october()
show_checks("October")
t9 = pd.read_csv(R.fe / "table9_regular_vs_irregular.csv")
t9.pivot_table(index="condition", columns="model", values=["top1", "mean_rank", "n_trials", "n_items"], sort=False).round(3)
""")

# ------------------------------------------------------------------ 3
md(r"""
## 3. The no-step baseline (Figure 3, diamonds and panel b)

How often is the correct past already the nearest word to its base, with no step at all? For the Word space this is recomputed from the token vectors in the results bundle (`word_token_means.npy`). On this CPU path it gives exactly the GPU run's ranks for all 885 verb pairs. The Wav2Vec baseline needs the 52 GB of raw layer-8 activations, so its committed per-verb table is used.
""")

code(r"""
rebuilt_no_step = R.no_step_word()
if rebuilt_no_step:
    show_checks("no-step")
t7 = pd.read_csv(R.pt / "tables/t7_zero_offset.csv")
t7.drop(columns="note").round(3)
""")

# ------------------------------------------------------------------ 4
md(r"""
## 4. Figures 2 and 3

`scripts/paper/make_paper_figs.py` draws the figures from the rebuilt tables (the paper's copies are in `paper/figures/`).
""")

code(r"""
R.figures()
display(Markdown("**Figure 2.** Same-class analogies: top-1 accuracy, 95% CIs over target words."))
display(Image(filename=str(R.fig_dir / "fig2_same_class_top1.png"), width=520))
display(Markdown("**Figure 3.** The regular step applied to each verb class: (a) top-1 with the random-pair floor (grey) and "
                 "the no-step baseline (diamonds); (b) step minus no step."))
display(Image(filename=str(R.fig_dir / "fig3_regular_step_to_irregular.png"), width=900))
""")

# ------------------------------------------------------------------ 5
md(r"""
## 5. Table 2: where the regular step lands

The most frequent wrong guess when the regular step is applied to an irregular base (Word space), from the rebuilt `t3_nearest_neighbours.csv`. The six verbs are examples picked by hand; the words and counts are computed (*feel* lists its two most frequent guesses).
""")

code(r"""
R.table2()
""")

# ------------------------------------------------------------------ 6
md(r"""
## 6. New analyses for the final paper

These answer the peer reviews; each one's numbers and suggested text are in `paper/revision_notes.md`.

### 6a. Can a regularization be retrieved at all? (Reviewer 1)

A regularized past such as *ringed* can only be predicted if somebody said it in the corpus. `scripts/past_tense/08_vocab_availability.py` checks, for every irregular target verb, whether a word type sounds like the base plus [t], [d] or [ɪd], and how often the misses land on it.
""")

code(r"""
R.vocab()
show_checks("08_vocab")
s8 = pd.read_csv(R.final / "t8_vocab_availability_summary.csv")
cols = ["model", "experiment", "n_target_pairs", "n_wrong", "share_wrong_base_plus_td", "n_pairs_avail_pron_any_td",
        "pron_any_td_avail_share_wrong_regularized", "pron_any_td_avail_share_wrong_ends_td", "pron_any_td_unavail_share_wrong_ends_td"]
s8[cols].round(3).style.hide(axis="index")
""")

md(r"""
### 6b. False friends for the regular endings (*coal : cold*, *way : weight*, *rap : rapid*)

Does a step between two unrelated words that differ by a final [d], [t] or [ɪd] work like a real past-tense step? The item list is hand-filtered (`results/false_friends/ff_items.csv`); `scripts/false_friends/regular_endings/02`–`05` rebuild the tables, and each script also checks its output against the committed copy.
""")

code(r"""
rebuilt_ff = R.false_friends()
show_checks("02_items", "03_cross", "04_offset", "05_homophones")
ffc = pd.read_csv(R.ff / "ff_cross_endings.csv")
ffc = ffc[(ffc.model == "Word") & ffc.apply(lambda r: r.direction.endswith(r.ending), axis=1)]
ffc[["ending", "direction", "n_trials", "n_targets", "top1", "no_step", "gain", "gain_lo", "gain_hi"]].round(3).style.hide(axis="index")
""")

md(r"""
### 6c. Probe seeds and last-third pooling (Reviewer 2)

Both need the GPU: two more probes trained with seeds 1 and 2, and analogy runs with each token pooled over the last third of its frames. Their summary tables are read as committed (`outputs/final/tables/t9_seed_variability.csv`, `t10_final_frames_pooling.csv`); the commands are in the README (route B) and in `outputs/final/run_log.md`.
""")

code(r"""
t9s = pd.read_csv(RP.REPO / "outputs/final/tables/t9_seed_variability.csv")
display(t9s[t9s.probe_seed.isin(["42", "1", "2"])][["probe_seed", "best_step", "val_mAP", "reg_to_reg_top1", "gain_regular",
        "gain_semi_regular", "gain_devoicing", "gain_vowel_change", "vowel_change_errors_ending_td",
        "vowel_change_errors_base_plus_td"]].round(3).style.hide(axis="index"))
t10 = pd.read_csv(RP.REPO / "outputs/final/tables/t10_final_frames_pooling.csv")
t10[["pooling", "target_class", "n_target_verbs", "top1", "no_step_top1", "gain", "gain_lo", "gain_hi", "random_floor_top1"]].round(3).style.hide(axis="index")
""")

# ------------------------------------------------------------------ 7
md(r"""
## 7. Figure 1, Table 1 and Figure 4 (Tanya's and Nigel's results)

**Figure 1** is Tanya's layer sweep: the analogy runs on every layer 0–11 (`hidden_states[L]`, as in the rest of the pipeline), one Word probe trained per layer on train-clean-100, on a GPU cluster (`scripts/layers/README.md`). Its per-trial files are not committed, so this notebook redraws the figure from her summary table `outputs/feasibility/layers/tables/layers_conditions.csv`.

**Table 1** compares 3CosAdd and 3CosMul at layer 8 on the same trials (`scripts/scoring/README.md`). The 3CosMul column is **recomputed** here: `scripts/layers/compare_layers.py` on her committed per-trial results (`outputs/feasibility/layers678_3cosadd_vs_3cosmul/raw_results/`, layers 6–8), checked against her table. The 3CosAdd column comes from the sweep and is read from her committed table.

The vowel-change false-friend analysis (Nigel) is `notebooks/geometry/ablaut_analogy.ipynb`; it writes `results/false_friends/ablaut/ff_ablaut_ranks.csv`. Its word pairs and trial counts do not depend on the probe. Its ranks do: the `.json` next to the table names the probe embeddings that produced them.
""")

code(r"""
R.scoring_mul()
show_checks("compare_layers")
team = R.teammates()
for _, row in team.iterrows():
    path = RP.REPO / row["expected file"]
    display(Markdown(f"**{row['paper item']}** ({row['from']}): " + ("found" if row.present else row.status)))
    if not row.present:
        continue
    if row["paper item"].startswith("Figure 1"):
        display(Image(filename=str(R.figure1(path)), width=640))
        best = pd.read_csv(RP.REPO / RP.LAYERS_DIR / "tables/layers_best.csv")
        best = best[best.condition.isin(list(R.TABLE1_ROWS.values())[:2])]
        display(Markdown("Best layer by mean rank (regular and irregular past). The draft's text numbers these layers "
                         "one higher (`docs/discrepancies.md`, D1)."))
        display(best[["model", "condition", "best_layer_mean_rank", "mean_rank"]].round(1).style.hide(axis="index"))
    elif row["paper item"].startswith("Table 1"):
        display(R.table1(path))
    else:
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        display(Markdown(f"Ranks from the probe embeddings `{meta['embeddings']}` (best checkpoint "
                         f"`{Path(meta['probe_best_checkpoint']).name}`, SHA-256 `{meta['embeddings_sha256'][:12]}…`). "
                         "The paper's Figure 4 used Nigel's test-clean probe; until its embeddings are committed, "
                         "the median-rank numbers of Figure 4 stay *waiting* below."))
        display(Image(filename=str(R.figure4(path)), width=560))
""")

# ------------------------------------------------------------------ 8
md(r"""
## 8. Every rebuilt table against the committed one
""")

code(r"""
checks = R.checks_frame()
checks.to_csv(R.out / "table_checks.csv", index=False)
display(checks.style.hide(axis="index"))
assert checks["matches committed"].all(), "a rebuilt table differs from the committed one"
print(f"all {len(checks)} rebuilt tables match the committed ones")
""")

# ------------------------------------------------------------------ 9
md(r"""
## 9. The numbers check: every number in the paper

`paper/numbers.csv` lists each number printed in the paper (and the new ones in the revision notes) with the table it comes from and how to compute it (`scripts/paper/build_numbers_csv.py` explains the columns). A number passes if the recomputed value rounds to the printed one (within half a unit of the last printed digit), or satisfies the stated bound for "at most" claims.

*origin*: **recomputed** = from a table rebuilt in this notebook; **committed table** / **committed file** = read from the repository (GPU-only results, the verb classes, the probe checkpoint); **waiting** = Tanya's or Nigel's results are not in the repository yet; **not checked** = a constant or a measured time with no table (see the note column). *status* **draft, to change** marks numbers whose sentence changes in the final paper (`paper/revision_notes.md`).
""")

code(r"""
nums = R.numbers_check()
nums.to_csv(R.out / "numbers_check.csv", index=False)
display(nums.groupby(["result", "origin"]).size().rename("numbers").to_frame())
bad = nums[nums.result.str.startswith(("FAIL", "ERROR"))]
display(Markdown(f"**{(nums.result == 'pass').sum()} of {len(nums)} numbers pass; {len(bad)} fail; "
                 f"{(nums.result == 'waiting').sum()} wait for Tanya or Nigel; {(nums.result == 'not checked').sum()} have no table.**"))
display(bad.style.hide(axis="index") if len(bad) else Markdown("No number differs from the paper beyond rounding."))
""")

code(r"""
nums[["id", "section", "text", "paper", "value", "result", "origin", "status"]].style.hide(axis="index")
""")

code(r"""
assert bad.empty, f"{len(bad)} numbers differ from the paper (see above)"
""")

# ------------------------------------------------------------------ 10
md(r"""
## 10. Manual steps and decisions

These were done by hand or by judgment; the notebook reads their results as inputs.

- **Verb classes are automatic** (`scripts/feasibility/common.py`, `auto_class`) and were not hand-checked. 64 of the 949 base–past pairs are excluded: 50 that the rules flag for a human check (modals, *lay/lie*, *meant*, *dealt*, …) and 14 on the original authors' exclusion list. The result is `outputs/past_tense/tables/vbd_classes.csv` (built by `scripts/past_tense/01_make_classes.py`).
- **The false-friend items** for the regular endings were filtered by hand: the rules are in `scripts/false_friends/regular_endings/ff_items.py`, every dropped candidate has a reason, and the reviewed list is `results/false_friends/ff_items.csv` (step 02 checks the generated list against it).
- **The probe was retrained**, because the original weights were not released, with the hyperparameters in the original code (`conf/model/ffff_32.yaml`). The checkpoint used in the paper is `results/probes/seed42/` (step 3,200); `seed1/` and `seed2/` are the two extra probes.
- **Homophones count as errors** (*new* for *knew*). A lenient score is computed afterwards and reported as a bound.
- **Judgments in the text**: the six example verbs of Table 2, and the split of the 52 base + [t]/[d] misses into unrelated words, accepted alternative pasts and true overregularizations (`docs/discrepancies.md`, D2).
- **Run on other hardware** (Tanya: Figure 1, Table 1): the layer sweep on a GPU cluster (12 layers, one probe per layer), and the 3CosMul runs on a Mac. The code is in this repository (`scripts/layers/`, `scripts/mac/`, `notebooks/layers/`); their summary tables and the 3CosMul per-trial results are committed.
- **The vowel-change false friends** (Nigel, Figure 4): `notebooks/geometry/ablaut_analogy.ipynb` picks the pairs by rules plus a short hand list of related words (`EXCLUDE_FF`), and scores them with a probe trained on test-clean. Nigel trained his own; the committed ranks come from Bart's test-clean probe until Nigel's is committed.
- **Needs a GPU, read as committed here**: the Wav2Vec no-step baseline (52 GB of activations), the seed probes and the last-third pooling runs. Route B in the README gives the commands.
""")

code(r"""
print(f"done in {time.time() - T0:.0f} s")
""")


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--execute", action="store_true", help="run the notebook in place after writing it")
    args = p.parse_args()
    nb = nbf.v4.new_notebook()
    nb.cells = cells
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb.metadata["language_info"] = {"name": "python"}
    nbf.write(nb, OUT)
    print(f"wrote {OUT.relative_to(REPO_ROOT).as_posix()} ({len(cells)} cells)")
    if args.execute:
        subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
                        "--ExecutePreprocessor.timeout=1800", str(OUT)], cwd=REPO_ROOT, check=True)
        print("executed in place")


if __name__ == "__main__":
    main()
