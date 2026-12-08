"""
Past-tense step 9 (final paper, Reviewer 2: "the probe was trained only once"): retrain the word probe with other
seeds and rerun the Word-space past-tense analyses with each, on the same analogy trials (analogy seed 42).

Per probe seed N, everything goes to outputs/final/seeds/seed<N>/ (gitignored except the summary table):

    model/                                   the probe (train_decoder.py, same settings as the paper's probe, plus
                                             +training_args.seed=N; src/train.py then also seeds the train/eval split)
    embeddings/librispeech-train-clean-100.npy  its frame embeddings (scripts/extract_model_embeddings.py)
    runs/word/                               02_run_analogies.py --model word with these embeddings
    data/, tables/                           03_summarize.py and 07_zero_offset_control.py --model word

and the comparison of all seeds goes to outputs/final/tables/t9_seed_variability.csv. Seed 42 is the paper's probe
(outputs/models/..., tables in outputs/past_tense/tables). Its train/eval split was drawn without a seed (before
src/train.py seeded it), so retraining with seed 42 would not give that probe back exactly.

Steps (default: all, in this order; each is skipped when its output is complete, so the script can be rerun):

    train      GPU, about 25 min per seed
    embed      GPU, 10-20 min per seed
    analogies  GPU, about 13 min per seed (20 experiments, 18,152 trials)
    summarize  CPU, under a minute
    zero       GPU or CPU, under a minute (no-step baseline with this probe)
    table      CPU, seconds

    python scripts/past_tense/09_seed_probes.py --seeds 1 2
    python scripts/past_tense/09_seed_probes.py --seeds 1 2 --steps table
"""

from argparse import ArgumentParser
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pt_common as P  # noqa: E402

sys.path.insert(0, str(P.REPO_ROOT / "scripts"))
import run_pipeline as RP  # noqa: E402

C = P.C
SPLIT, LAYER, PROBE = "train-clean-100", 8, "ffff_32"
STEPS = ["train", "embed", "analogies", "summarize", "zero", "table"]
SEEDS_ROOT = P.FINAL_OUT / "seeds"
MAIN_SEED = 42  # transformers.TrainingArguments default, used for the paper's probe
PY = sys.executable


def seed_dir(seed: int) -> Path:
    return SEEDS_ROOT / f"seed{seed}"


def embeddings_path(seed: int) -> Path:
    return seed_dir(seed) / "embeddings" / f"librispeech-{SPLIT}.npy"


def rel(path: Path) -> str:
    return Path(path).resolve().relative_to(P.REPO_ROOT).as_posix()


def run_script(args: list[str]):
    """Run a past-tense script with the final-paper run log; it logs its own row."""
    cmd = [PY, *args, "--run-log", rel(P.FINAL_RUN_LOG)]
    print("[09]", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=P.REPO_ROOT, check=True)


def logged(name: str, fn):
    start = datetime.now()
    try:
        fn()
    except BaseException as e:
        P.log_run(name, start, datetime.now(), f"FAILED: {type(e).__name__} {str(e).strip().splitlines()[0][:200] if str(e).strip() else ''}")
        raise
    P.log_run(name, start, datetime.now(), "done")


# --------------------------------------------------------------------------- steps

def step_train(paths, seed, device):
    out = seed_dir(seed) / "model"
    if RP.is_done(out):
        print(f"[09] seed {seed}: probe up to date ({out})")
        return
    logged(f"09_seed_probes.py: train probe seed {seed} -> {rel(out)}",
           lambda: RP.stage_train(paths, SPLIT, LAYER, PROBE, device, smoke=False, out=out,
                                  extra_overrides=(f"+training_args.seed={seed}",)))


def step_embed(paths, seed, device):
    out = embeddings_path(seed)
    if RP.is_done(out):
        print(f"[09] seed {seed}: embeddings up to date ({out})")
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    logged(f"09_seed_probes.py: embed with probe seed {seed} -> {rel(out)}",
           lambda: RP.stage_embed(paths, SPLIT, SPLIT, LAYER, PROBE, device, model_dir=seed_dir(seed) / "model", out=out))


def step_analogies(seed, device):
    runs = seed_dir(seed) / "runs"
    if (runs / "word" / "experiment_results.csv").exists():
        print(f"[09] seed {seed}: analogies up to date")
        return
    resume = ["--resume"] if (runs / "word").exists() else []
    run_script(["scripts/past_tense/02_run_analogies.py", "--model", "word", "--embeddings", rel(embeddings_path(seed)),
                "--out-root", rel(runs), "--device", device, *resume])


def step_summarize(seed):
    run_script(["scripts/past_tense/03_summarize.py", "--runs-root", rel(seed_dir(seed) / "runs"),
                "--out-dir", rel(seed_dir(seed))])


def step_zero(seed, device):
    run_script(["scripts/past_tense/07_zero_offset_control.py", "--model", "word", "--embeddings",
                rel(embeddings_path(seed)), "--out-dir", rel(seed_dir(seed)), "--device", device])


# --------------------------------------------------------------------------- comparison table

def probe_state(model_dir: Path) -> dict:
    """Best checkpoint (lowest eval loss, as early stopping chose it) and its validation mAP."""
    cks = sorted(model_dir.glob("checkpoint-*"), key=lambda p: int(p.name.rsplit("-", 1)[1]))
    state = json.loads((cks[-1] / "trainer_state.json").read_text())
    best = Path(state["best_model_checkpoint"].replace("\\", "/")).name
    best_step = int(best.rsplit("-", 1)[1])
    ev = {h["step"]: h for h in state["log_history"] if "eval_loss" in h}
    return {"best_step": best_step, "last_step": state["global_step"], "val_mAP": ev[best_step]["eval_mAP"],
            "val_loss": ev[best_step]["eval_loss"]}


def seed_row(seed: int, model_dir: Path, tables: Path) -> dict:
    t1 = pd.read_csv(tables / "t1_transfer_summary.csv")
    t4 = pd.read_csv(tables / "t4_overreg_proxy.csv")
    t7 = pd.read_csv(tables / "t7_zero_offset.csv")
    w1, w4, w7 = (d[d.model == "Word"] for d in (t1, t4, t7))
    r = {"probe_seed": seed, **probe_state(model_dir)}
    rr = w1[w1.experiment == "reg_to_reg"].iloc[0]
    r |= {"reg_to_reg_top1": rr.top1, "reg_to_reg_top1_lo": rr.top1_lo, "reg_to_reg_top1_hi": rr.top1_hi}
    g = w7.set_index("target_class")
    for c in P.PAST_CLASSES:
        r |= {f"no_step_{c}": g.loc[c, "zero_offset_top1"], f"step_{c}": g.loc[c, "regular_step_top1"],
              f"gain_{c}": g.loc[c, "step_minus_zero"]}
    r |= {"gain_regular_lo": g.loc["regular", "diff_lo"], "gain_regular_hi": g.loc["regular", "diff_hi"]}
    irr = g.loc[P.IRREGULAR_CLASSES, "step_minus_zero"]
    r |= {"largest_irregular_gain": irr.max(), "largest_irregular_gain_class": irr.idxmax()}
    v = w4[w4.experiment == "reg_to_vowel_change"].iloc[0]
    r |= {"vowel_change_errors_ending_td": v.share_ends_td, "vowel_change_errors_ending_td_lo": v.share_ends_td_lo,
          "vowel_change_errors_ending_td_hi": v.share_ends_td_hi,
          "vowel_change_errors_base_plus_td": v.share_base_plus_td}
    return r


def step_table(seeds: list[int]):
    rows = [seed_row(MAIN_SEED, C.MODEL_DIR, P.MAIN_TABLES)]
    rows += [seed_row(s, seed_dir(s) / "model", seed_dir(s) / "tables") for s in seeds]
    t = pd.DataFrame(rows)
    num = t.select_dtypes("number").drop(columns=["probe_seed"])
    summary = pd.DataFrame([{"probe_seed": "mean", **num.mean().to_dict()},
                            {"probe_seed": "min", **num.min().to_dict()},
                            {"probe_seed": "max", **num.max().to_dict()}])
    out = pd.concat([t.astype({"probe_seed": str}), summary], ignore_index=True)
    out["note"] = ("Word space, layer 8, train-clean-100; same analogy trials (seed 42) for every probe; "
                   "seed 42 = the paper's probe (its train/eval split was not seeded)")
    P.FINAL_OUT.joinpath("tables").mkdir(parents=True, exist_ok=True)
    path = P.FINAL_OUT / "tables" / "t9_seed_variability.csv"
    out.to_csv(path, index=False)
    show = ["probe_seed", "best_step", "val_mAP", "reg_to_reg_top1", "gain_regular", "largest_irregular_gain",
            "largest_irregular_gain_class", "vowel_change_errors_ending_td", "vowel_change_errors_base_plus_td"]
    print(C.md_table(out[show], index=False))
    print("wrote", rel(path))


def main(args):
    os.chdir(RP.REPO_ROOT)
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, [str(RP.REPO_ROOT), os.environ.get("PYTHONPATH")]))
    os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
    RP.set_tmp_dir(Path(args.tmp_dir).resolve())
    P.configure(run_log=P.FINAL_RUN_LOG)
    paths = RP.Paths("w2v2", Path(args.hot_dir) if args.hot_dir else None)
    steps = STEPS if args.steps == "all" else args.steps.split(",")
    for s in steps:
        if s not in STEPS:
            raise SystemExit(f"unknown step {s}; choose from {STEPS}")
    if MAIN_SEED in args.seeds:
        raise SystemExit("seed 42 is the paper's probe; choose other seeds")

    for seed in args.seeds:
        if "train" in steps:
            step_train(paths, seed, args.device)
        if "embed" in steps:
            step_embed(paths, seed, args.device)
        if "analogies" in steps:
            step_analogies(seed, args.device)
        if "summarize" in steps:
            step_summarize(seed)
        if "zero" in steps:
            step_zero(seed, args.device)
    if "table" in steps:
        step_table(args.seeds)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__, formatter_class=lambda prog: __import__("argparse").RawDescriptionHelpFormatter(prog))
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2])
    p.add_argument("--steps", default="all", help=f"'all' or comma-separated subset of {STEPS}")
    p.add_argument("--device", default="cuda")
    p.add_argument("--hot-dir", default=None, help="SSD directory holding a copy of the hidden states (paper: F:/morph2vec_hot)")
    p.add_argument("--tmp-dir", default=str(RP.REPO_ROOT / "outputs" / "tmp"))
    main(p.parse_args())
