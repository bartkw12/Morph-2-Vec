"""
Route A of the final paper: rebuild the paper's tables on a CPU from the committed trial-level data, check every
rebuilt table against the committed one, rebuild the figures, and check every number in the paper
(paper/numbers.csv) against the rebuilt tables. reproduce_paper.ipynb (built by
scripts/paper/build_reproduce_notebook.py) runs these steps one by one; the whole chain also runs from the command line:

    python scripts/paper/reproduce.py [--out outputs/reproduce]

Everything is written under --out (default outputs/reproduce/, not committed). Nothing in the repo is changed.

Inputs, all committed unless noted:
    outputs/feasibility/data/*.parquet            the October runs (Figure 2, the reproduction, the false friends)
    outputs/past_tense/runs/*/experiment_results.csv, data/label_pron.parquet, tables/vbd_classes.csv
                                                  the midpoint run (Figure 3, Table 2, the in-text numbers)
    outputs/false_friends/regular_endings/work/{labels.json,token_label.npy,spans.npy}
    outputs/false_friends/regular_endings/work/word_token_means.npy
                                                  NOT committed (41 MB): from the results bundle. Without it, the
                                                  Word no-step baseline and three false-friend tables are taken from
                                                  the committed tables, and the numbers check says so.
    outputs/feasibility/layers678_3cosadd_vs_3cosmul/raw_results/   Tanya's 3CosMul trials (Table 1's Mul column)
Tables that need a GPU or the 52 GB hidden states (the Wav2Vec no-step baseline, the seed probes, last-third
pooling, Tanya's layer sweep and her 3CosAdd column) and Nigel's table are read as committed; paper/numbers.csv
marks every number's origin.
"""

from argparse import ArgumentParser
import filecmp
import hashlib
import importlib.util
import json
import math
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
for sub in ("scripts/feasibility", "scripts", "scripts/past_tense", "scripts/false_friends/regular_endings"):
    sys.path.insert(0, str(REPO / sub))
import common as C  # noqa: E402
import pt_common as P  # noqa: E402

OUT = REPO / "outputs/reproduce"
NUMBERS = REPO / "paper/numbers.csv"
TOKEN_MEANS = "outputs/false_friends/regular_endings/work/word_token_means.npy"
BUNDLE_MANIFEST = "outputs/false_friends/regular_endings/work/MANIFEST.json"
FF_DIR = "outputs/false_friends/regular_endings"
LAYERS_DIR = "outputs/feasibility/layers"                          # Tanya's layer sweep (layers 0-11)
L678_DIR = "outputs/feasibility/layers678_3cosadd_vs_3cosmul"       # Tanya's 3CosAdd vs 3CosMul (layers 6-8)
L678_COND = f"{L678_DIR}/tables/conditions.csv"
L678_MUL = L678_COND + "#3CosMul"  # numbers.csv key for its 3CosMul rows, which route A recomputes
TEAMMATES = {
    "Figure 1 (layer sweep)": ("Tanya", f"{LAYERS_DIR}/tables/layers_conditions.csv", "scripts/layers/README.md"),
    "Table 1 (3CosAdd vs 3CosMul)": ("Tanya", L678_COND, "scripts/scoring/README.md"),
    "Figure 4 (vowel-change false friends)": ("Nigel", "results/false_friends/ablaut/ff_ablaut_ranks.csv",
                                              "scripts/false_friends/ablaut/README.md"),
}


def rel(path: Path) -> str:
    return Path(path).resolve().relative_to(REPO).as_posix()


def load_module(path: str, name: str):
    """Import a numbered script (07_zero_offset_control.py) as a module."""
    spec = importlib.util.spec_from_file_location(name, REPO / path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# --------------------------------------------------------------------------- comparing tables

def compare(new: Path, committed: Path) -> tuple[bool, str]:
    """Byte-identical, or the same table: same shape and columns, equal text, numbers within 1e-9."""
    if filecmp.cmp(new, committed, shallow=False):
        return True, "byte-identical"
    if new.suffix == ".parquet":
        a, b = pd.read_parquet(new), pd.read_parquet(committed)
    else:  # git may check a CSV out with other line endings
        a, b = pd.read_csv(new, keep_default_na=False), pd.read_csv(committed, keep_default_na=False)
    if a.shape != b.shape or list(a.columns) != list(b.columns):
        return False, f"DIFFERS: shape {a.shape} vs {b.shape}"
    num = [c for c in a.columns if pd.api.types.is_numeric_dtype(a[c]) and pd.api.types.is_numeric_dtype(b[c])]
    other = [c for c in a.columns if c not in num]
    if not a[other].astype(str).equals(b[other].astype(str)):
        bad = [c for c in other if not a[c].astype(str).equals(b[c].astype(str))]
        return False, f"DIFFERS in {bad[:5]}"
    x, y = a[num].to_numpy(float), b[num].to_numpy(float)
    same_nan = np.array_equal(np.isnan(x), np.isnan(y))
    diff = np.nanmax(np.abs(x - y)) if x.size and not np.isnan(x).all() else 0.0
    if not same_nan or diff > 1e-9:
        return False, f"DIFFERS: max |difference| {diff:.3g}"
    return True, f"same values (max |difference| {diff:.1g})"


class Reproduction:
    """Holds where each table comes from (rebuilt here, or committed) and the result of each check."""

    MARKER = ".reproduce_paper"

    def __init__(self, out: Path = OUT, fresh: bool = True):
        """`fresh` empties `out` first, so that no file from an earlier run can stand in for one this run failed
        to write. Only a folder this class made (it holds the marker file) is emptied."""
        self.out = Path(out)
        if fresh and self.out.exists() and any(self.out.iterdir()):
            if not (self.out / self.MARKER).exists():
                raise SystemExit(f"{self.out} is not empty and was not made by reproduce.py; choose another --out")
            shutil.rmtree(self.out)
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / self.MARKER).write_text("made by scripts/paper/reproduce.py; emptied on each run\n", encoding="utf-8")
        self.run_log = self.out / "run_log.md"
        if not self.run_log.exists():
            self.run_log.write_text("# reproduce_paper run log (scripts append rows here, not to the repo's logs)\n\n"
                                    "| # | start | end | command | outcome |\n|---|---|---|---|---|\n", encoding="utf-8")
        self.rebuilt = {}  # committed repo path -> rebuilt file
        self.checks = []
        self.pt = self.out / "past_tense"
        self.fe = self.out / "feasibility/tables"
        self.ff = self.out / "false_friends"
        self.final = self.out / "final/tables"
        self.fig_dir = self.out / "figures"
        self.paper_tables = self.out / "paper_tables"

    # ------------------------------------------------------------------ helpers
    def token_means(self) -> Path | None:
        p = REPO / TOKEN_MEANS
        return p if p.exists() else None

    def bundle_status(self) -> str:
        p = self.token_means()
        if p is None:
            return (f"results bundle not found: {TOKEN_MEANS} is missing. Download morph2vec_results_bundle_v1.zip "
                    "(README, Quick start) and unzip it in the repo root. Without it, the Word no-step baseline and "
                    "three false-friend tables are read as committed.")
        m = REPO / BUNDLE_MANIFEST
        if m.exists():
            entry = next((f for f in json.loads(m.read_text(encoding="utf-8"))["files"] if f["path"] == TOKEN_MEANS), None)
            if entry:
                h = hashlib.sha256(p.read_bytes()).hexdigest()
                if h != entry["sha256"]:
                    raise SystemExit(f"{TOKEN_MEANS}: SHA-256 {h} does not match the bundle manifest")
                return f"results bundle found: {TOKEN_MEANS} matches MANIFEST.json (SHA-256)"
        return f"{TOKEN_MEANS} found (no bundle manifest next to it, so its hash was not checked)"

    def run(self, script: str, *args: str, quiet: bool = True) -> str:
        """Run a repo script with this Python, from the repo root; fail loudly with its error output."""
        cmd = [sys.executable, script, *map(str, args)]
        r = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if r.returncode != 0:
            raise RuntimeError(f"{' '.join(cmd)} failed:\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}")
        if not quiet:
            print(r.stdout)
        return r.stdout

    def check(self, committed: str, new: Path, step: str):
        ok, detail = compare(new, REPO / committed)
        self.rebuilt[committed] = Path(new)
        self.checks.append({"step": step, "table": committed, "matches committed": ok, "detail": detail})
        if not ok:
            print(f"MISMATCH: {committed}: {detail}")

    def checks_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.checks)

    # ------------------------------------------------------------------ 1. midpoint run (Figure 3, Table 2, text)
    def midpoint(self):
        """03_summarize.py on the committed experiment_results.csv of both spaces -> t1-t6, trials.parquet."""
        self.run("scripts/past_tense/03_summarize.py", "--out-dir", self.pt, "--run-log", self.run_log)
        for name in ["t1_transfer_summary", "t2_two_bin", "t3_nearest_neighbours", "t4_overreg_proxy", "t5_vowel_split",
                     "t6_similarity", "t6_similarity_fit", "sanity_checks"]:
            self.check(f"outputs/past_tense/tables/{name}.csv", self.pt / f"tables/{name}.csv", "03_summarize.py")
        self.check("outputs/past_tense/data/trials.parquet", self.pt / "data/trials.parquet", "03_summarize.py")

    # ------------------------------------------------------------------ 2. October runs (Figure 2, reproduction)
    def october(self):
        """The feasibility notebook's tables 2, 3, 4, 7 and 9, with the same code (scripts/feasibility/
        build_notebook.py, the cells that save them) on the committed October trials."""
        from summarize_analogy_results import unambiguous_results
        results = pd.concat([pd.read_parquet(C.DATA / f"results_{m.lower()}.parquet") for m in C.MODELS],
                            ignore_index=True)
        vbd = pd.read_parquet(C.DATA / "vbd_trials.parquet")
        pairs = pd.read_parquet(C.DATA / "pairs_vbd.parquet")
        self.fe.mkdir(parents=True, exist_ok=True)
        save = lambda df, name: (df.to_csv(self.fe / f"{name}.csv", index=False),
                                 self.check(f"outputs/feasibility/tables/{name}.csv", self.fe / f"{name}.csv",
                                            "October tables"))

        u = unambiguous_results(results)
        u_excl = u[~u.excluded]
        s3 = C.rank_summary(u_excl, ["model", "src_inflection", "tgt_inflection"])
        unexcl = u.groupby(["model", "src_inflection", "tgt_inflection"]).gt_label_rank.mean().rename("mean_rank_no_exclusions")
        s3 = s3.merge(unexcl.reset_index(), on=["model", "src_inflection", "tgt_inflection"])
        s3["paper_mean_rank"] = [C.PAPER_FIG3[(m, a, b)] for m, a, b in zip(s3.model, s3.src_inflection, s3.tgt_inflection)]
        save(s3, "table2_fig3_reproduction")

        grid = u_excl.assign(
            src=lambda d: d.src_inflection.map({"NNS": "Noun", "VBZ": "Verb"}) + " [" + d.src_allomorph.map(C.ALLOMORPH_IPA) + "]",
            tgt=lambda d: d.tgt_inflection.map({"NNS": "Noun", "VBZ": "Verb"}) + " [" + d.tgt_allomorph.map(C.ALLOMORPH_IPA) + "]")
        s4 = C.rank_summary(grid, ["model", "src", "tgt"])
        save(s4, "table3_fig4_allomorphs")

        pts = []
        for _, r in s3.iterrows():
            pts.append({"model": r.model, "figure": "Fig. 3", "cell": f"{r.src_inflection}→{r.tgt_inflection}",
                        "paper": r.paper_mean_rank, "ours": r.mean_rank})
        for _, r in s4.iterrows():
            if r.src in C.PAPER_FIG4[r.model].index and r.tgt in C.PAPER_FIG4[r.model].columns:
                pts.append({"model": r.model, "figure": "Fig. 4", "cell": f"{r.src}→{r.tgt}",
                            "paper": C.PAPER_FIG4[r.model].loc[r.src, r.tgt], "ours": r.mean_rank})
        pts = pd.DataFrame(pts)
        pts["ratio"] = pts.ours / pts.paper
        save(pts, "table4_reproduction_agreement")

        reg = vbd[(vbd.experiment == "regular") & (vbd.class_from == "regular") & ~vbd.authors_excluded].copy()
        top3 = reg.allomorph_from_canon.value_counts().head(3).index.tolist()
        assert set(top3) == {"T", "D", "IH D"}, top3
        reg3 = reg[reg.allomorph_from_canon.isin(top3) & reg.allomorph_to_canon.isin(top3)].copy()
        lab = {"T": "[t]", "D": "[d]", "IH D": "[ɪd]"}
        reg3["src"], reg3["tgt"] = reg3.allomorph_from_canon.map(lab), reg3.allomorph_to_canon.map(lab)
        save(C.rank_summary(reg3, ["model", "src", "tgt"]), "table7_vbd_allomorph_grid")

        flagged = set(C.SUPPLETIVE_PAIRS) | set(C.HOMOGRAPH_PASTS) \
            | set(map(tuple, pairs.loc[pairs.inflected.isin(C.MODAL_PASTS) | (pairs.n_pasts_for_base > 1), ["base", "inflected"]].to_numpy()))
        vreg = vbd[(vbd.experiment == "regular") & ~vbd.authors_excluded]
        irr = vreg[vreg.class_from == "irregular"]
        is_flagged = [(b, i) in flagged or (b2, i2) in flagged
                      for b, i, b2, i2 in zip(irr.base_from, irr.inflected_from, irr.base_to, irr.inflected_to)]
        rres = results[(results.experiment == "regular") & ~results.excluded]
        pairs[["auto_class", "auto_reason"]] = pairs.apply(C.auto_class, axis=1, result_type="expand")
        clean_regular = set(map(tuple, pairs.loc[pairs.auto_class.str.startswith("regular_"), ["base", "inflected"]].to_numpy()))
        vr = vreg[vreg.class_from == "regular"]
        is_clean = [(b, i) in clean_regular and (b2, i2) in clean_regular
                    for b, i, b2, i2 in zip(vr.base_from, vr.inflected_from, vr.base_to, vr.inflected_to)]
        conds7 = {
            "past\nregular": vr,
            "past regular\n(auto-class\nregular only)": vr[np.array(is_clean)],
            "past\nirregular": irr,
            "past irregular\n(no modals, be,\nhomographs)": irr[~np.array(is_flagged)],
            "plural NNS\nregular": rres[(rres.group0 == "NNS") & (rres.group1 == True)],  # noqa: E712
            "3sg VBZ\nregular": rres[(rres.group0 == "VBZ") & (rres.group1 == True)],  # noqa: E712
            "random pair\n(→ NNS / VBZ)": results[results.experiment.isin(["random_to_NNS", "random_to_VBZ"])],
        }
        d7 = pd.concat([d.assign(condition=k) for k, d in conds7.items()], ignore_index=True)
        s7 = C.rank_summary(d7, ["model", "condition"])
        save(s7.assign(condition=s7.condition.str.replace("\n", " ")), "table9_regular_vs_irregular")

    # ------------------------------------------------------------------ 3. no-step baseline, Word space
    def no_step_word(self) -> bool:
        """07_zero_offset_control.py's Word baseline on the CPU, from the token means in the bundle (equal to the
        GPU run for all 885 pairs; run log, Phase 5). The Wav2Vec baseline needs the 52 GB hidden states: its
        committed per-verb table is used for t7_zero_offset.csv. Returns False without the bundle."""
        tables = self.pt / "tables"
        tables.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO / "outputs/past_tense/tables/t7_zero_offset_per_verb_wav2vec.csv",
                        tables / "t7_zero_offset_per_verb_wav2vec.csv")
        if self.token_means() is None:
            shutil.copyfile(REPO / "outputs/past_tense/tables/t7_zero_offset.csv", tables / "t7_zero_offset.csv")
            print("no bundle: t7_zero_offset.csv copied from the committed table (Figure 3's diamonds and panel b)")
            return False
        import ff_common as F
        z07 = load_module("scripts/past_tense/07_zero_offset_control.py", "zero_offset_control")
        space = F.TokenSpace(F.WORK, self.token_means())
        v = pd.read_csv(P.CLASSES_CSV, keep_default_na=False)
        v = v[v.past_class != "exclude"]
        rows = []
        for base, past in zip(v.base, v.inflected):
            r, nearest = space.zero_offset(base, past)
            rows.append({"base": base, "inflected": past, "zero_rank": r, "zero_top1": r == 0, "zero_nearest": nearest})
        z = pd.DataFrame(rows).merge(v[["base", "inflected", "past_class"]], on=["base", "inflected"])
        t = pd.read_parquet(self.pt / "data/trials.parquet", columns=["model", "experiment", "base_to", "gt_label", "top1"])
        t = t[(t.model == "Word") & t.experiment.astype(str).isin(["reg_to_reg"] + [f"reg_to_{c}" for c in P.IRREGULAR_CLASSES])]
        step = t.groupby(["base_to", "gt_label"]).top1.agg(step_top1="mean", step_trials="size").reset_index()
        z = z.merge(step, left_on=["base", "inflected"], right_on=["base_to", "gt_label"], how="left") \
            .drop(columns=["base_to", "gt_label"])
        z.insert(0, "model", "Word")
        z.to_csv(tables / "t7_zero_offset_per_verb_word.csv", index=False)
        self.check("outputs/past_tense/tables/t7_zero_offset_per_verb_word.csv",
                   tables / "t7_zero_offset_per_verb_word.csv", "no-step baseline (Word)")
        per_model = [pd.read_csv(p) for p in sorted(tables.glob("t7_zero_offset_per_verb_*.csv"))]
        s = pd.concat([z07.class_summary(d, d.model.iloc[0]) for d in per_model], ignore_index=True)
        s.to_csv(tables / "t7_zero_offset.csv", index=False)
        self.check("outputs/past_tense/tables/t7_zero_offset.csv", tables / "t7_zero_offset.csv",
                   "no-step baseline (Word rebuilt, Wav2Vec committed)")
        return True

    # ------------------------------------------------------------------ 4. regularization availability (new)
    def vocab(self):
        self.run("scripts/past_tense/08_vocab_availability.py", "--out-dir", self.final, "--run-log", self.run_log)
        for name in ["t8_vocab_availability", "t8_vocab_availability_summary"]:
            self.check(f"outputs/final/tables/{name}.csv", self.final / f"{name}.csv", "08_vocab_availability.py")

    # ------------------------------------------------------------------ 5. regular-ending false friends (new)
    def false_friends(self) -> bool:
        """03_cross_endings.py always; 02, 04 and 05 need the token means (bundle). Each script also checks its
        CSV against the committed one (--reference)."""
        ref = REPO / FF_DIR
        self.run(f"scripts/false_friends/regular_endings/03_cross_endings.py", "--out-dir", self.ff, "--reference", ref)
        self.check(f"{FF_DIR}/ff_cross_endings.csv", self.ff / "ff_cross_endings.csv", "03_cross_endings.py")
        if self.token_means() is None:
            print("no bundle: ff_items.csv, ff_summary.csv, ff_offset_alignment.csv, ff_homophones.csv read as committed")
            return False
        tm = self.token_means()
        for script, names in [("02_items_and_summary.py", ["ff_items.csv", "ff_summary.csv"]),
                              ("04_offset_alignment.py", ["ff_offset_alignment.csv"]),
                              ("05_homophones.py", ["ff_homophones.csv"])]:
            self.run(f"scripts/false_friends/regular_endings/{script}", "--out-dir", self.ff, "--token-means", tm,
                     "--reference", ref)
            for n in names:
                self.check(f"{FF_DIR}/{n}", self.ff / n, script)
        return True

    # ------------------------------------------------------------------ 5b. Table 1's 3CosMul column (Tanya)
    def scoring_mul(self, n_boot: int = 2000) -> pd.DataFrame:
        """The 3CosMul rows of Tanya's conditions.csv (layers 6-8, both spaces), recomputed with her
        scripts/layers/compare_layers.py from her committed per-trial results (raw_results/). Her 3CosAdd rows come
        from the cluster layer sweep, whose per-trial files are not committed, so they are read as committed."""
        sys.path.insert(0, str(REPO / "scripts/layers"))
        import compare_layers as CL
        raw = REPO / L678_DIR / "raw_results"
        paths, results = CL.results_paths, C.RESULTS
        CL.results_paths = lambda layer: {"Word": raw / f"word/w2v2_{layer}/experiment_results.csv.gz",
                                          "Wav2Vec": raw / f"wav2vec/w2v2_{layer}/experiment_results.csv.gz"}
        try:
            pairs = CL.load_pairs()
            cond = pd.concat([CL.layer_tables(layer, pairs, n_boot)[1] for layer in (6, 7, 8)], ignore_index=True)
        finally:
            CL.results_paths, C.RESULTS = paths, results  # compare_layers sets C.RESULTS; restore it
        ref = pd.read_csv(REPO / L678_COND)
        ref = ref[ref.method == "3CosMul"]
        cond = cond.assign(method="3CosMul")[ref.columns.tolist()]
        out = self.out / "layers678"
        out.mkdir(parents=True, exist_ok=True)
        new, committed = out / "conditions_3cosmul.csv", out / "conditions_3cosmul_committed.csv"
        cond.to_csv(new, index=False)
        ref.to_csv(committed, index=False)
        ok, detail = compare(new, committed)
        self.rebuilt[L678_MUL] = new
        self.checks.append({"step": "compare_layers.py (3CosMul rows)", "table": L678_COND, "matches committed": ok,
                            "detail": detail})
        if not ok:
            print(f"MISMATCH: {L678_COND} (3CosMul rows): {detail}")
        return cond

    # ------------------------------------------------------------------ 6. paper figures and Table 2
    def figures(self) -> list[Path]:
        """make_paper_figs.py on the rebuilt tables. Run midpoint, october and no_step_word first."""
        self.run("scripts/paper/make_paper_figs.py", "--out-dir", self.fig_dir, "--pt-tables", self.pt / "tables",
                 "--fe-tables", self.fe)
        return sorted(self.fig_dir.glob("*.png"))

    TABLE2 = [("catch", "caught", ["catch'd"]), ("come", "came", ["comed"]), ("build", "built", ["builded"]),
              ("think", "thought", ["thanked"]), ("feel", "felt", ["failed", "filled"]), ("be", "was", ["bade"])]

    def table2(self) -> pd.DataFrame:
        """Paper Table 2 from the rebuilt t3_nearest_neighbours.csv (Word space, regular step -> irregular targets).
        The six rows were picked by hand as examples; the words and counts are computed."""
        t3 = pd.read_csv(self.rebuilt.get("outputs/past_tense/tables/t3_nearest_neighbours.csv",
                                          REPO / "outputs/past_tense/tables/t3_nearest_neighbours.csv"))
        rows = []
        for base, past, landed in self.TABLE2:
            r = t3[(t3.model == "Word") & (t3.base == base) & (t3.past == past)].iloc[0]
            words = [r[f"wrong{k}"] for k in range(1, len(landed) + 1)]
            assert words == landed, (base, past, words, landed)
            n = sum(int(r[f"wrong{k}_n"]) for k in range(1, len(landed) + 1))
            rows.append({"base": base, "correct_past": past, "landed_on": ", ".join(words), "trials_landed": n,
                         "trials": int(r.n_trials), "experiment": r.experiment})
        df = pd.DataFrame(rows)
        self.paper_tables.mkdir(parents=True, exist_ok=True)
        df.to_csv(self.paper_tables / "table2_where_the_step_lands.csv", index=False)
        return df

    # ------------------------------------------------------------------ 7. the numbers check
    def source(self, path: str) -> tuple[Path, str]:
        if path in self.rebuilt:
            return self.rebuilt[path], "recomputed"
        path = path.split("#")[0]  # a part of a table (e.g. its 3CosMul rows) that was not rebuilt: the whole table
        return REPO / path, "committed table" if "/tables/" in path or path.startswith(FF_DIR) else "committed file"

    @staticmethod
    def load(path: Path) -> pd.DataFrame:
        if path.is_dir() and path.name == "probes":  # results/probes/<seed>/{trainer_state,config}.json
            rows = []
            for d in sorted(path.iterdir()):
                st = json.loads((d / "trainer_state.json").read_text(encoding="utf-8"))
                cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
                best = next(e for e in st["log_history"] if e.get("step") == st["global_step"] and "eval_mAP" in e)
                rows.append({"probe": d.name, "best_step": st["global_step"], "eval_mAP": best["eval_mAP"],
                             "eval_loss": best["eval_loss"], "patience": st["stateful_callbacks"]["EarlyStoppingCallback"]["args"]["early_stopping_patience"],
                             **{k: cfg[k] for k in ("input_dim", "output_dim", "num_layers", "margin", "learning_rate", "weight_decay")}})
            return pd.DataFrame(rows)
        if path.suffix == ".parquet":
            return pd.read_parquet(path)
        if path.suffix == ".json":
            return pd.json_normalize(json.loads(path.read_text(encoding="utf-8")), max_level=1)
        return pd.read_csv(path, encoding="utf-8")

    def numbers_check(self, numbers: Path = NUMBERS) -> pd.DataFrame:
        reg = pd.read_csv(numbers, keep_default_na=False, dtype=str)
        cache, out = {}, []

        def one(x):
            x = x.squeeze() if isinstance(x, (pd.Series, pd.DataFrame)) else x
            if isinstance(x, (pd.Series, pd.DataFrame)):
                raise ValueError(f"expected one value, got {len(x)}")
            return x.item() if hasattr(x, "item") else x

        for r in reg.itertuples(index=False):
            row = {"id": r.id, "section": r.section, "text": r.text, "paper": r.paper, "status": r.status}
            if r.status.startswith("waiting") or not r.table:
                row |= {"value": "", "origin": r.status if r.status.startswith("waiting") else "no table (see note)",
                        "result": "waiting" if r.status.startswith("waiting") else "not checked"}
                out.append(row)
                continue
            path, origin = self.source(r.table)
            try:
                if path not in cache:
                    cache[path] = self.load(path)
                d = cache[path]
                d = d.query(r.query, engine="python") if r.query else d
                ns = {"d": d, "np": np, "pd": pd, "one": one, "pct": lambda x: 100 * one(x), "len": len}
                v = float(eval(r.expr, ns))  # noqa: S307 -- expressions come from the committed paper/numbers.csv
            except Exception as e:  # report, do not stop: one bad row must not hide the others
                out.append(row | {"value": "", "origin": origin, "result": f"ERROR: {type(e).__name__}: {e}"})
                continue
            dec = int(r.decimals or 0)
            paper = float(r.paper)
            tol = 0.5 * 10 ** -dec + 1e-9
            ok = {"=": abs(v - paper) <= tol, "<=": v <= paper + tol, "<": v < paper + tol,
                  ">=": v >= paper - tol}[r.op or "="]
            row |= {"value": f"{v:.{dec}f}" if math.isfinite(v) else str(v), "origin": origin,
                    "result": "pass" if ok else "FAIL"}
            out.append(row)
        return pd.DataFrame(out)

    # ------------------------------------------------------------------ teammates' sections
    # Table 1's rows and Figure 1's lines: Tanya's condition names (scripts/layers/compare_layers.py)
    TABLE1_ROWS = {"regular": "past regular (auto-class regular only)",
                   "irregular": "past irregular (no modals, be, homographs)",
                   "plural": "plural NNS regular", "3sg": "3sg VBZ regular", "random": "random pair (→ NNS / VBZ)"}

    def figure1(self, path: Path) -> Path:
        """Paper Figure 1 from Tanya's layers_conditions.csv (layers 0-11 = hidden_states[L], as in our pipeline):
        mean rank per layer with 95% item-bootstrap CIs. Her own version is
        outputs/feasibility/layers/figures/fig_layers_conditions.png."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        sw = pd.read_csv(path)
        fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.6), sharey=True)
        styles = {"regular": ("#0072B2", "-"), "irregular": ("#D55E00", "-"), "plural": ("#009E73", "--"),
                  "3sg": ("#CC79A7", "--"), "random": ("#999999", ":")}
        for ax, space in zip(axes, ["Word", "Wav2Vec"]):
            for key, cond in self.TABLE1_ROWS.items():
                s = sw[(sw.model == space) & (sw.condition == cond)].sort_values("layer")
                color, ls = styles[key]
                ax.plot(s.layer, s.mean_rank, ls=ls, color=color, lw=1, marker="o", ms=2, label=key)
                ax.fill_between(s.layer, s.mean_lo, s.mean_hi, color=color, alpha=0.15, lw=0)
            ax.set(yscale="log", xlabel="wav2vec2-base layer", title=space, xticks=range(0, 12))
        axes[0].set_ylabel("mean rank (log; lower is better)")
        axes[1].legend(fontsize=6, frameon=False)
        self.fig_dir.mkdir(parents=True, exist_ok=True)
        out = self.fig_dir / "fig1_layer_sweep.png"
        fig.savefig(out, dpi=200, bbox_inches="tight")
        plt.close(fig)
        return out

    def table1(self, path: Path) -> pd.DataFrame:
        """Paper Table 1 (layer 8, mean rank): 3CosAdd from Tanya's committed conditions.csv, 3CosMul as recomputed
        by scoring_mul() (or as committed, if that step has not run)."""
        t = pd.read_csv(path)
        mul = pd.read_csv(self.rebuilt[L678_MUL]) if L678_MUL in self.rebuilt else t[t.method == "3CosMul"]
        t = pd.concat([t[t.method == "3CosAdd"], mul])
        t = t[t.layer == 8].replace({"condition": {v: k for k, v in self.TABLE1_ROWS.items()}})
        p = t.pivot_table(index="condition", columns=["model", "method"], values="mean_rank")
        return p.reindex(list(self.TABLE1_ROWS))[["Wav2Vec", "Word"]].round(1)

    def figure4(self, path: Path) -> Path:
        """Paper Figure 4 from Nigel's ff_ablaut_ranks.csv (format: scripts/false_friends/ablaut/README.md)."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        r = pd.read_csv(path)
        r["log_rank"] = np.log10(r["rank"].astype(float) + 1)
        order = r.groupby("condition").log_rank.median().sort_values().index.tolist()
        fig, ax = plt.subplots(figsize=(4.5, 0.3 * len(order) + 0.8))
        ax.boxplot([r.loc[r.condition == c, "log_rank"] for c in order], orientation="horizontal", widths=0.6)
        ax.set_yticks(range(1, len(order) + 1), order)
        ax.set_xlabel("log10(rank + 1) (0 = target is nearest)")
        ax.tick_params(axis="y", labelsize=6)
        self.fig_dir.mkdir(parents=True, exist_ok=True)
        out = self.fig_dir / "fig4_ablaut_false_friends.png"
        fig.savefig(out, dpi=200, bbox_inches="tight")
        plt.close(fig)
        return out

    @staticmethod
    def teammates() -> pd.DataFrame:
        rows = []
        for item, (who, path, readme) in TEAMMATES.items():
            there = (REPO / path).exists()
            rows.append({"paper item": item, "from": who, "expected file": path, "present": there,
                         "status": "found" if there else f"waiting for {who}'s results (see {readme})"})
        return pd.DataFrame(rows)


def main(args):
    start = datetime.now()
    R = Reproduction(args.out)
    print(R.bundle_status())
    R.midpoint(); R.october(); R.no_step_word(); R.vocab(); R.false_friends(); R.scoring_mul()
    R.figures(); print(R.table2().to_string(index=False))
    checks = R.checks_frame()
    print(checks.to_string(index=False))
    nums = R.numbers_check()
    print(nums.result.value_counts().to_string())
    print(nums[~nums.result.isin(["pass", "waiting", "not checked"])].to_string(index=False))
    print(f"done in {(datetime.now() - start).total_seconds():.0f} s")
    if not checks["matches committed"].all() or (nums.result.str.startswith(("FAIL", "ERROR"))).any():
        raise SystemExit("reproduction FAILED (see above)")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT)
    main(p.parse_args())
