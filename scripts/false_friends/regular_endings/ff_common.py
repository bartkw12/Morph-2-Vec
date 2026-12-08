"""
Shared setup of the regular-ending false-friend analysis (coal : cold, way : weight, rap : rapid).

The analysis first ran in a cloud session against staged copies of the repo outputs. These scripts are that code,
moved into the repo for the final paper (handoff §4): the `/mnt/...` paths are replaced by repo paths, and the setup
that `cross2.py` used to `exec` out of `analyze.py` lives here. The computations are unchanged; the rerun must
reproduce the cloud session's CSVs exactly (--reference).

Run order, from the repo root in the morph2vec env:

    00_token_index.py          labels.json, token_label.npy, spans.npy from the analogy spec        CPU, seconds
    01_token_means.py          word_token_means.npy: probe frame embeddings mean-pooled per token    CPU, reads 2.2 GB
    02_items_and_summary.py    ff_items.csv (rules in ff_items.py, checked against the reviewed list
                               results/false_friends/ff_items.csv) and ff_summary.csv               CPU, ~1 min
    03_cross_endings.py        ff_cross_endings.csv                                                  CPU, seconds
    04_offset_alignment.py     ff_offset_alignment.csv                                               CPU, seconds
    05_homophones.py           ff_homophones.csv                                                     CPU, seconds
    06_fig_slide.py            fig_false_friends_slide.{png,pdf} (presentation slide, not a paper figure)

Outputs go to outputs/false_friends/regular_endings/ (CSVs committed; work/ is local). Inputs are read from the repo
(or from MORPH2VEC_ROOT, see scripts/feasibility/common.py): the October runs (outputs/feasibility/data), the
midpoint run (outputs/past_tense/tables and data), the analogy spec and the probe's frame embeddings.
"""

from argparse import ArgumentParser, RawDescriptionHelpFormatter
import filecmp
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "feasibility"))
import common as C  # noqa: E402

OUT = C.REPO_ROOT / "outputs/false_friends/regular_endings"
WORK = OUT / "work"
REVIEWED_ITEMS = C.REPO_ROOT / "results/false_friends/ff_items.csv"
PT = C.ROOT / "outputs/past_tense"
CLASSES_CSV = PT / "tables/vbd_classes.csv"
ENDS = {"D": "[d]", "T": "[t]", "IH D": "[ɪd]"}


def parser(description: str, token_means: bool = True) -> ArgumentParser:
    p = ArgumentParser(description=description, formatter_class=RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", type=Path, default=OUT, help="where the CSVs go (default %(default)s)")
    p.add_argument("--work-dir", type=Path, default=WORK,
                   help="labels.json, token_label.npy, spans.npy, word_token_means.npy (default %(default)s)")
    if token_means:
        p.add_argument("--token-means", type=Path, default=None,
                       help="word_token_means.npy (default: <work-dir>/word_token_means.npy)")
    p.add_argument("--reference", type=Path, default=None,
                   help="folder with the cloud session's outputs; the new CSV must equal the one there")
    return p


# --------------------------------------------------------------------------- the Word token space (was zero.py)

class TokenSpace:
    """334,008 Word-space token vectors (A), each token's label index (S), the labels and their indices."""

    def __init__(self, work_dir: Path, token_means: Path | None = None):
        token_means = token_means or work_dir / "word_token_means.npy"
        for f in (token_means, work_dir / "token_label.npy", work_dir / "labels.json"):
            if not f.exists():
                raise SystemExit(f"missing {f}: run 00_token_index.py and 01_token_means.py first")
        self.A = np.load(token_means)
        self.S = np.load(work_dir / "token_label.npy")
        self.labels = json.loads((work_dir / "labels.json").read_text(encoding="utf-8"))
        self.li = {l: i for i, l in enumerate(self.labels)}
        self.An = self.A / np.clip(np.linalg.norm(self.A, axis=1, keepdims=True), 1e-8, None)

    def zero_offset(self, base: str, target: str) -> tuple[int, str]:
        """Same as 07_zero_offset_control.zero_offset: guess = base tokens themselves."""
        A, S, An, labels = self.A, self.S, self.An, self.labels
        b, p = self.li[base], self.li[target]
        bf = np.where(S == b)[0]
        pred = A[bf] / np.linalg.norm(A[bf], axis=1, keepdims=True)
        d = (1 - pred @ An.T).mean(0)
        d[bf] = np.inf
        order = d.argsort()
        ranks = np.empty_like(order); ranks[order] = np.arange(len(order))
        r = ranks[S == p].min()
        return int(r), labels[S[order[0]]]

    def type_means(self) -> np.ndarray:
        """One unit-length vector per word type: the mean of its tokens (align.py, homophone.py)."""
        cnt = np.bincount(self.S, minlength=len(self.li)).astype(float)
        M = np.zeros((len(self.li), self.A.shape[1])); np.add.at(M, self.S, self.A); M /= np.maximum(cnt, 1)[:, None]
        return M / np.linalg.norm(M, axis=1, keepdims=True), cnt


# --------------------------------------------------------------------------- inputs shared by 02 and 03

def regular_allomorphs() -> dict:
    v = pd.read_csv(CLASSES_CSV, keep_default_na=False)
    reg = v[v.past_class == "regular"][["base", "inflected", "allomorph"]]
    return {(b, i): a for b, i, a in reg.itertuples(index=False)}


def zero_maps() -> dict:
    """No-step top-1 per (base, past) from the midpoint run's per-verb tables (07_zero_offset_control.py)."""
    zero = {m: pd.read_csv(PT / f"tables/t7_zero_offset_per_verb_{f}.csv")
            for m, f in [("Word", "word"), ("Wav2Vec", "wav2vec")]}
    return {m: {(b, i): z for b, i, z in zip(d.base, d.inflected, d.zero_top1)} for m, d in zero.items()}


def october_results() -> pd.DataFrame:
    res = pd.concat([pd.read_parquet(C.DATA / f"results_{f}.parquet") for f in ("word", "wav2vec")])
    res["experiment"] = res.experiment.astype(str)
    res["top1"] = res.gt_label_rank == 0
    return res


def reviewed_items() -> pd.DataFrame:
    return pd.read_csv(REVIEWED_ITEMS, keep_default_na=False)


def kept_pairs(items: pd.DataFrame) -> set:
    return {(b, f) for b, f, k in zip(items.base, items.ff, items.keep) if k}


# --------------------------------------------------------------------------- statistics (was analyze.py)

def boot(df, col, unit="base_to", n=2000, seed=0):
    g = df.groupby(unit)[col].agg(["sum", "count"])
    s, c = g["sum"].to_numpy(float), g["count"].to_numpy(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(g), size=(n, len(g)))
    est = s.sum() / c.sum()
    bs = s[idx].sum(1) / c[idx].sum(1)
    return est, *np.quantile(bs, [0.025, 0.975])


class Summary:
    """Rows of ff_summary.csv / ff_cross_endings.csv: top-1, no-step and gain with CIs over target verbs."""

    def __init__(self):
        self.rows = []

    def add(self, df, model, ending, direction, source):
        if len(df) == 0:
            return
        r = {"model": model, "ending": ENDS[ending], "direction": direction, "step_source": source,
             "n_trials": len(df), "n_targets": df.base_to.nunique(), "n_sources": df.base_from.nunique()}
        r["top1"], r["top1_lo"], r["top1_hi"] = boot(df, "top1")
        r["median_rank"] = df.gt_label_rank.median()
        if "zero" in df and df.zero.notna().all():
            r["no_step"], r["no_step_lo"], r["no_step_hi"] = boot(df, "zero")
            df = df.assign(gain=df.top1.astype(float) - df.zero.astype(float))
            r["gain"], r["gain_lo"], r["gain_hi"] = boot(df, "gain")
        self.rows.append(r)

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows)


# --------------------------------------------------------------------------- output and the reference check

def write_csv(df: pd.DataFrame, out_dir: Path, name: str, reference: Path | None):
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / name
    df.to_csv(path, index=False, lineterminator="\n")  # LF on every OS, like the cloud session's files
    print("wrote", path)
    if reference is not None:
        check_reference(path, reference / name)


def check_reference(path: Path, ref: Path):
    """Byte-identical, or else equal to the last printed digit (the handoff's acceptance rule)."""
    if not ref.exists():
        raise SystemExit(f"no reference file {ref}")
    if filecmp.cmp(path, ref, shallow=False):
        print(f"reference check: {path.name} is byte-identical to {ref}")
        return
    a, b = pd.read_csv(path, keep_default_na=False), pd.read_csv(ref, keep_default_na=False)
    if a.shape != b.shape or list(a.columns) != list(b.columns):
        raise SystemExit(f"reference check FAILED: {path.name} has shape {a.shape}, reference {b.shape}")
    num = a.select_dtypes("number").columns
    other = a.columns.difference(num)
    same_text = a[other].astype(str).equals(b[other].astype(str))
    diff = (a[num] - b[num]).abs().max().max() if len(num) else 0.0
    if not same_text or diff > 1e-9:
        raise SystemExit(f"reference check FAILED: {path.name} differs (text equal: {same_text}, max |diff| {diff:g})")
    print(f"reference check: {path.name} equals {ref} (not byte-identical; max |diff| {diff:g})")
