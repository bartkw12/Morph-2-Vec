"""
Past-tense step 10 (final paper, Reviewer 2: does mean pooling over the whole word hide the ending?): pool each
token's probe frames over its last third only (at least one frame; state_space "mean_last_frac") instead of all
frames, and rerun the Word-space analyses on the same trials (analogy seed 42). The probe is linear, so this needs
only its frame embeddings, not the hidden states.

Everything goes to outputs/final/pooling/last_third/ (gitignored except the summary table):

    runs/word/        02_run_analogies.py --model word --agg-fn mean_last_frac:1/3   GPU, about 13 min
    data/, tables/    03_summarize.py and 07_zero_offset_control.py with the same pooling (CPU / GPU, minutes)

and the comparison with the paper's mean pooling to outputs/final/tables/t10_final_frames_pooling.csv: per target
class, top-1 of the regular step, the random-pair floor, the no-step baseline and the gain, with CIs over target verbs.

Steps (default: all, in this order; analogies is skipped when its results exist):

    python scripts/past_tense/10_final_frames_pooling.py
    python scripts/past_tense/10_final_frames_pooling.py --steps table
"""

from argparse import ArgumentParser, RawDescriptionHelpFormatter
from pathlib import Path
import subprocess
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pt_common as P  # noqa: E402

C = P.C
STEPS = ["analogies", "summarize", "zero", "table"]
AGG = f"mean_last_frac:{1 / 3!r}"  # 'mean_last_frac:0.3333333333333333'
OUT = P.FINAL_OUT / "pooling" / "last_third"
PY = sys.executable


def rel(path: Path) -> str:
    return Path(path).resolve().relative_to(P.REPO_ROOT).as_posix()


def run_script(args: list[str]):
    """Run a past-tense script with the final-paper run log; it logs its own row."""
    cmd = [PY, *args, "--run-log", rel(P.FINAL_RUN_LOG)]
    print("[10]", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=P.REPO_ROOT, check=True)


def step_analogies(device: str):
    runs = OUT / "runs"
    if (runs / "word" / "experiment_results.csv").exists():
        print("[10] analogies up to date")
        return
    resume = ["--resume"] if (runs / "word").exists() else []
    run_script(["scripts/past_tense/02_run_analogies.py", "--model", "word", "--agg-fn", AGG, "--out-root", rel(runs),
                "--device", device, *resume])


def step_summarize():
    run_script(["scripts/past_tense/03_summarize.py", "--runs-root", rel(OUT / "runs"), "--out-dir", rel(OUT)])


def step_zero(device: str):
    run_script(["scripts/past_tense/07_zero_offset_control.py", "--model", "word", "--agg-fn", AGG,
                "--out-dir", rel(OUT), "--device", device])


def rows_for(pooling: str, tables: Path) -> list[dict]:
    t1 = pd.read_csv(tables / "t1_transfer_summary.csv")
    t7 = pd.read_csv(tables / "t7_zero_offset.csv")
    t1, t7 = t1[t1.model == "Word"].set_index("experiment"), t7[t7.model == "Word"].set_index("target_class")
    rows = []
    for c in P.PAST_CLASSES:
        tgt = "reg" if c == "regular" else c
        step, floor, z = t1.loc[f"reg_to_{tgt}"], t1.loc[f"random_to_{tgt}"], t7.loc[c]
        rows.append({"pooling": pooling, "target_class": c, "n_trials": step.n_trials, "n_target_verbs": step.n_target_verbs,
                     "top1": step.top1, "top1_lo": step.top1_lo, "top1_hi": step.top1_hi,
                     "random_floor_top1": floor.top1, "no_step_top1": z.zero_offset_top1,
                     "gain": z.step_minus_zero, "gain_lo": z.diff_lo, "gain_hi": z.diff_hi,
                     "median_rank": step.median_rank, "mean_rank": step.mean_rank})
    return rows


def step_table():
    t = pd.DataFrame(rows_for("mean (paper)", P.MAIN_TABLES) + rows_for("mean of last third", OUT / "tables"))
    t["note"] = ("Word space, layer 8, train-clean-100, paper's probe; same trials (seed 42) for both poolings; "
                 "last third = mean of the last ceil(n/3) frames of each token; CIs over target verbs")
    out = P.FINAL_OUT / "tables" / "t10_final_frames_pooling.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(out, index=False)
    wide = t.pivot(index="target_class", columns="pooling", values=["top1", "no_step_top1", "gain"]).reindex(P.PAST_CLASSES)
    wide.columns = [f"{a} | {b}" for a, b in wide.columns]
    print(C.md_table(wide.round(3).reset_index(), index=False))
    print("wrote", rel(out))


def main(args):
    P.configure(run_log=P.FINAL_RUN_LOG)
    steps = STEPS if args.steps == "all" else args.steps.split(",")
    for s in steps:
        if s not in STEPS:
            raise SystemExit(f"unknown step {s}; choose from {STEPS}")
    if "analogies" in steps:
        step_analogies(args.device)
    if "summarize" in steps:
        step_summarize()
    if "zero" in steps:
        step_zero(args.device)
    if "table" in steps:
        step_table()


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__, formatter_class=RawDescriptionHelpFormatter)
    p.add_argument("--steps", default="all", help=f"'all' or comma-separated subset of {STEPS}")
    p.add_argument("--device", default="cuda")
    main(p.parse_args())
