"""
Compare a per-layer table from the layer sweep (Tanya's runs) with our main layer-8 run (final paper, handoff 5.2).

Ours: outputs/feasibility/tables/table9_regular_vs_irregular.csv, the October runs with the paper's probe
(Word space) and raw wav2vec2 layer 8 (Wav2Vec space), `regular` experiment, VBD trials, same-class analogies
(regular -> regular, irregular -> irregular). Two subsets each, as in the feasibility notebook:
    regular    all 960 trials | 886 with both pairs auto-classed regular (Figure 2 of the draft)
    irregular  all 947 trials | 716 without modals, be and homographs (Figure 2 of the draft)
(1,000 sampled per class; the trials with a base the original authors excluded are dropped first.)

Our layer index is Hugging Face's: hidden_states[8] = output of Transformer block 8 (hidden_states[0] is the
feature projection; scripts/extract_hidden_states.py:130). A sweep that numbers the blocks from 0 (for example
hooks on encoder.layers[i]) calls the same layer 7, and its "layer 8" is our 9. So if the sweep's layer k+1 matches
our layer k better than its layer k does, that is flagged as a possible off-by-one. With only layer 8 on our side,
the flag compares the sweep's layers 7, 8 and 9 with our 8.

Mean ranks of irregular targets are dominated by a few far-off trials, so the comparison also reports whether a
sweep value lies inside our 95% CI (resampling target verbs) and the log10 ratio sweep / ours.

Input: a CSV in long format with one row per layer x space x condition, columns (rename with --col):
    layer       integer, as the sweep numbers it
    space       Word / Wav2Vec (also accepted: word, probe; wav2vec, w2v2, raw)
    condition   regular / irregular (anything containing "irreg" is irregular; rows without "reg", such as
                random pairs, are ignored)
    mean_rank   mean rank (0 = nearest word)
    top1        optional, top-1 accuracy

    python scripts/layers/compare_with_main_run.py <sweep.csv> [--col layer=Layer --col mean_rank="Mean rank"]
    python scripts/layers/compare_with_main_run.py --self-test
"""

from argparse import ArgumentParser
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "feasibility"))
import common as C  # noqa: E402

OUR_LAYER = 8
SUBSETS = {  # table9 condition -> (condition, subset)
    "past regular": ("regular", "all"),
    "past regular (auto-class regular only)": ("regular", "figure 2"),
    "past irregular": ("irregular", "all"),
    "past irregular (no modals, be, homographs)": ("irregular", "figure 2"),
}
# the draft's two sets of "layer 8" numbers (handoff 5.2), for reference
PAPER = pd.DataFrame([
    ("Word", "regular", 4.4, 1.9), ("Word", "irregular", 1338, 1520),
    ("Wav2Vec", "regular", 4.8, 4.2), ("Wav2Vec", "irregular", 1721, 1267),
], columns=["space", "condition", "paper_table1", "paper_text"])
SPACE_ALIASES = {"word": "Word", "probe": "Word", "wav2vec": "Wav2Vec", "w2v2": "Wav2Vec", "raw": "Wav2Vec",
                 "wav2vec2": "Wav2Vec"}


def ours() -> pd.DataFrame:
    t9 = pd.read_csv(C.TABLES / "table9_regular_vs_irregular.csv", encoding="utf-8")
    t9 = t9[t9.condition.isin(SUBSETS)].copy()
    t9[["condition", "subset"]] = t9.condition.map(SUBSETS).tolist()
    return t9.rename(columns={"model": "space"})[["space", "condition", "subset", "mean_rank", "mean_lo", "mean_hi",
                                                  "top1", "n_trials", "n_items"]]


def load_sweep(path: Path, col_map: dict) -> pd.DataFrame:
    s = pd.read_csv(path).rename(columns={v: k for k, v in col_map.items()})
    missing = {"layer", "space", "condition", "mean_rank"} - set(s.columns)
    if missing:
        raise SystemExit(f"{path}: missing columns {sorted(missing)}; map them with --col name=<column in the file>")
    s["space"] = s.space.astype(str).str.strip().map(lambda x: SPACE_ALIASES.get(x.lower(), x))
    cond = s.condition.astype(str).str.lower()
    keep = cond.str.contains("reg")  # regular / irregular; random pairs, -s etc. have no counterpart in table9's past rows
    if (~keep).any():
        print(f"ignoring {(~keep).sum()} rows with other conditions: {sorted(s.condition[~keep].astype(str).unique())}")
    s, cond = s[keep].copy(), cond[keep]
    s["condition"] = np.where(cond.str.contains("irreg"), "irregular", "regular")
    s["layer"] = s.layer.astype(int)
    bad = set(s.space) - {"Word", "Wav2Vec"}
    if bad:
        raise SystemExit(f"unknown space values {sorted(bad)}")
    return s[["layer", "space", "condition", "mean_rank"] + (["top1"] if "top1" in s.columns else [])]


def compare(sweep: pd.DataFrame, ref: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per sweep layer: its value next to ours; per space x condition x subset: which sweep layer matches best."""
    m = sweep.merge(ref, on=["space", "condition"], suffixes=("_sweep", "_ours"))
    m["log10_ratio"] = np.log10((m.mean_rank_sweep + 1) / (m.mean_rank_ours + 1))  # +1: ranks can be 0
    m["inside_our_ci"] = m.mean_rank_sweep.between(m.mean_lo, m.mean_hi)
    rows = []
    for (space, cond, subset), g in m.groupby(["space", "condition", "subset"]):
        g = g.set_index("layer")
        best = int(g.log10_ratio.abs().idxmin())
        near = g.loc[g.index.isin([OUR_LAYER - 1, OUR_LAYER, OUR_LAYER + 1])]
        best_near = int(near.log10_ratio.abs().idxmin()) if len(near) else None
        if OUR_LAYER not in g.index:
            flag = "sweep has no layer 8"
        elif best_near == OUR_LAYER + 1 and not g.at[OUR_LAYER, "inside_our_ci"]:
            flag = "OFF-BY-ONE? sweep layer 9 matches our 8, its layer 8 is outside our CI"
        elif best_near == OUR_LAYER + 1:
            flag = "sweep layer 9 is closest, but its layer 8 is inside our CI too"
        elif best_near == OUR_LAYER - 1:
            flag = "sweep layer 7 is closest (numbering shifted the other way?)"
        elif g.at[OUR_LAYER, "inside_our_ci"]:
            flag = "consistent: sweep layer 8 inside our CI"
        else:
            flag = "sweep layer 8 closest of 7-9, but outside our CI"
        r = {"space": space, "condition": cond, "subset": subset, "our_layer8": g.mean_rank_ours.iloc[0],
             "our_lo": g.mean_lo.iloc[0], "our_hi": g.mean_hi.iloc[0], "n_trials": g.n_trials.iloc[0],
             "best_layer_overall": best, "best_layer_7_to_9": best_near, "flag": flag}
        for k in (OUR_LAYER - 1, OUR_LAYER, OUR_LAYER + 1):
            r[f"sweep_layer{k}"] = g.at[k, "mean_rank_sweep"] if k in g.index else np.nan
        rows.append(r)
    verdict = pd.DataFrame(rows).merge(PAPER, on=["space", "condition"], how="left")
    return m.sort_values(["space", "condition", "subset", "layer"]), verdict


def report(sweep_path: Path, col_map: dict, out: Path | None) -> pd.DataFrame:
    detail, verdict = compare(load_sweep(sweep_path, col_map), ours())
    cols = ["space", "condition", "subset", "n_trials", "our_layer8", "our_lo", "our_hi", "sweep_layer7",
            "sweep_layer8", "sweep_layer9", "paper_table1", "paper_text", "best_layer_7_to_9", "flag"]
    show = verdict[cols].copy()
    num = show.select_dtypes("number").columns.drop(["n_trials", "best_layer_7_to_9"], errors="ignore")
    show[num] = show[num].map(lambda x: "" if pd.isna(x) else f"{x:,.1f}")
    print(C.md_table(show, index=False))
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        detail.to_csv(out.with_name(out.stem + "_by_layer.csv"), index=False)
        verdict.to_csv(out, index=False)
        print("wrote", out, "and", out.with_name(out.stem + "_by_layer.csv"))
    return verdict


def self_test():
    """Synthetic sweeps: one whose layer k+1 is our layer k (must be flagged), one aligned with ours (must not)."""
    ref = ours()
    fig2 = ref[ref.subset == "figure 2"].set_index(["space", "condition"]).mean_rank
    rng = np.random.default_rng(0)
    for shift, expect in [(1, "OFF-BY-ONE"), (0, "consistent")]:
        rows = []
        for (space, cond), v in fig2.items():
            for layer in range(1, 13):
                # our layer 8 value sits at sweep layer 8 + shift; other layers are 3-10x off
                val = v * (1 + rng.uniform(-0.02, 0.02)) if layer == OUR_LAYER + shift else v * rng.uniform(3, 10)
                rows.append({"Layer": layer, "Space": "probe" if space == "Word" else "w2v2",
                             "Condition": f"{cond} past", "Mean rank": val})
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "sweep.csv"
            pd.DataFrame(rows).to_csv(p, index=False)
            print(f"\nself-test, sweep shifted by {shift}:")
            v = report(p, {"layer": "Layer", "space": "Space", "condition": "Condition", "mean_rank": "Mean rank"}, None)
        got = v[v.subset == "figure 2"].flag
        assert got.str.startswith(expect).all(), (shift, got.tolist())
    print("\nself-test passed: the shifted sweep is flagged OFF-BY-ONE in all four cells, the aligned one is not")


def parse_cols(items: list[str]) -> dict:
    out = {}
    for it in items or []:
        k, _, v = it.partition("=")
        if k not in {"layer", "space", "condition", "mean_rank", "top1"} or not v:
            raise SystemExit(f"--col {it!r}: use name=<column>, name one of layer, space, condition, mean_rank, top1")
        out[k] = v
    return out


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__, formatter_class=lambda prog: __import__("argparse").RawDescriptionHelpFormatter(prog))
    p.add_argument("sweep", nargs="?", type=Path, help="the sweep's per-layer CSV")
    p.add_argument("--col", action="append", help="map a column: name=<column in the file> (repeatable)")
    p.add_argument("--out", type=Path, default=C.REPO_ROOT / "outputs/final/tables/layer_comparison.csv")
    p.add_argument("--self-test", action="store_true", help="run on two synthetic sweeps and check the flags")
    a = p.parse_args()
    if a.self_test:
        self_test()
    elif a.sweep:
        report(a.sweep, parse_cols(a.col), a.out)
    else:
        p.error("give the sweep CSV or --self-test")
