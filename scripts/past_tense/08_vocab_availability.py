"""
Past-tense step 8 (final paper, Reviewer 1: "a regularization can only be retrieved if it was spoken"): for every
irregular target verb, is a regularized past (ringed, throwed) among the 32,046 word types the analogy can retrieve,
and how often do the misses land on it when it is?

Inputs (midpoint run, no analogies are rerun): outputs/past_tense/data/trials.parquet and label_pron.parquet
(03_summarize.py), outputs/past_tense/tables/vbd_classes.csv and t4_overreg_proxy.csv (the check below).

A word type is a regularization of a target verb if, by
    pronunciation, predicted   its most common aligner pronunciation is the base's plus the allomorph phonology
                               predicts ([t] after a voiceless consonant, [ɪd] after /t d/ in either aligner spelling,
                               IH D or AH D, [d] otherwise; common.guess_past_allomorph)
    pronunciation, any t/d     ... plus any of T, D, IH D, AH D. This is the paper's "base + [t]/[d]" (the 6%), as
                               03_summarize.overreg_proxy counts it, so only this criterion has the same numerator
    spelling                   base+ed, base+d, base+'d, doubled final consonant+ed, y -> ied (cross-check: catch'd)
The true past and its homophones (vbd_classes.past_homophones) never count. A pronunciation match may be an unrelated
word (see + t = seat, be + t = beat), and so may a spelling match (be + d = bed); the per-verb table lists every
match as "label [pronunciation] tokens", where tokens counts the word's tokens in the analogy candidate set (at most
100 per word; label_pron.n_tokens), so such cases can be read off.

Writes outputs/final/tables/:
    t8_vocab_availability.csv          per model x experiment x target verb: the matches under each criterion,
                                       trials, misses, and misses that landed on a regularization
    t8_vocab_availability_summary.csv  per model x experiment (and all four regular -> irregular experiments
                                       pooled): share of target verbs with a regularization available, and the
                                       regularization rate among misses for verbs with and without one
Rates are trial-weighted with 95% CIs from resampling target base verbs (common.bootstrap_ci), as in t4. For verbs
without an available form the regularization rate is 0 by construction (a miss can only land on a word that exists),
so the summary also gives, for both groups, the share of misses that end in T/D (t4's share_ends_td, the paper's 66%).

    python scripts/past_tense/08_vocab_availability.py [--out-dir <folder>] [--run-log <run_log.md>]
"""

from argparse import ArgumentParser
from datetime import datetime
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pt_common as P  # noqa: E402

C = P.C
TD_ENDINGS = ("T", "D", "IH D", "AH D")  # as in 03_summarize.py
SOURCES = {"reg": "regular", "random": "random"}
EXPERIMENTS = [f"{s}_to_{c}" for s in SOURCES for c in P.IRREGULAR_CLASSES]
POOLED = "reg_to_irregular (pooled)"
CRITERIA = {"pron_predicted": "pronunciation, predicted allomorph", "pron_any_td": "pronunciation, any t/d/ɪd",
            "spelling": "spelling"}
VOWELS = set("aeiou")


def predicted_forms(base_pron: str) -> set[str]:
    a = C.guess_past_allomorph(base_pron.split())
    return {f"{base_pron} {e}" for e in (["IH D", "AH D"] if a == "IH D" else [a])}


def spelling_forms(base: str) -> set[str]:
    f = {base + "ed", base + "'d"}
    if base.endswith("e"):
        f.add(base + "d")
    if len(base) >= 3 and base[-1] not in VOWELS | {"w", "x", "y"} and base[-2] in VOWELS and base[-3] not in VOWELS:
        f.add(base + base[-1] + "ed")  # stop -> stopped, run -> runned
    if len(base) >= 2 and base[-1] == "y" and base[-2] not in VOWELS:
        f.add(base[:-1] + "ied")  # fly -> flied
    return f


def availability(targets: pd.DataFrame, prons: pd.DataFrame, classes: pd.DataFrame) -> pd.DataFrame:
    """One row per target (base, past): the word types that would count as its regularization, per criterion."""
    by_pron = prons.groupby("pron").label.apply(list).to_dict()
    n_tok = prons.set_index("label").n_tokens.to_dict()
    pron_of = prons.set_index("label").pron.to_dict()
    vbd_of_base = classes.groupby("base").inflected.apply(set).to_dict()
    rows = []
    for t in targets.itertuples(index=False):
        not_cand = {t.past, *str(t.past_homophones or "").split()}
        r = {"base": t.base, "past": t.past, "target_class": t.target_class, "base_pron": t.base_pron,
             "past_pron": t.past_pron, "expected_allomorph": C.guess_past_allomorph(t.base_pron.split())}
        found = {
            "pron_predicted": {lab for p in predicted_forms(t.base_pron) for lab in by_pron.get(p, [])},
            "pron_any_td": {lab for e in TD_ENDINGS for lab in by_pron.get(f"{t.base_pron} {e}", [])},
            "spelling": {lab for lab in spelling_forms(t.base) if lab in n_tok},
        }
        for k, labs in found.items():
            labs = sorted(labs - not_cand, key=lambda x: (-n_tok[x], x))
            r[f"avail_{k}"] = bool(labs)
            r[f"forms_{k}"] = "; ".join(f"{x} [{pron_of[x]}] {n_tok[x]}" for x in labs)
            r[f"_set_{k}"] = set(labs)
        # a regular doublet of the same verb (burn: burnt and burned) is a real English past, not an error
        r["doublet_vbd_of_base"] = "; ".join(sorted((r["_set_pron_any_td"] | r["_set_spelling"])
                                                    & vbd_of_base.get(t.base, set())))
        rows.append(r)
    return pd.DataFrame(rows)


def per_verb(trials: pd.DataFrame, avail: pd.DataFrame) -> pd.DataFrame:
    a = avail.set_index(["base", "past"])
    rows = []
    for (model, exp, base, past), g in trials.groupby(["model", "experiment", "base_to", "gt_label"], observed=True):
        v = a.loc[(base, past)]
        wrong = g[~g.top1]
        r = {"model": model, "experiment": exp, "source": SOURCES[exp.split("_to_")[0]], "base": base, "past": past}
        r |= {c: v[c] for c in avail.columns if not c.startswith("_set_") and c not in ("base", "past")}
        r |= {"n_trials": len(g), "top1": g.top1.mean(), "n_wrong": len(wrong)}
        for k in CRITERIA:
            r[f"n_wrong_on_{k}"] = int(wrong.predicted_label.isin(v[f"_set_{k}"]).sum())
        # the 03_summarize definition (any guess pronounced base + t/d/ɪd); equals n_wrong_on_pron_any_td unless a
        # guess is the true past's homophone with that pronunciation
        pp = wrong.predicted_pron.fillna("")
        r["n_wrong_base_plus_td_t4"] = int(sum(any(p == f"{b} {e}" for e in TD_ENDINGS)
                                               for p, b in zip(pp, wrong.base_to_pron)))
        r["wrong_regularizations"] = ", ".join(
            f"{lab} {n}" for lab, n in wrong.predicted_label[wrong.predicted_label.isin(
                v["_set_pron_any_td"] | v["_set_spelling"])].value_counts().items())
        rows.append(r)
    order = {e: i for i, e in enumerate(EXPERIMENTS)}
    return pd.DataFrame(rows).sort_values(["model", "experiment", "base"], key=lambda s: s.map(order)
                                          if s.name == "experiment" else s).reset_index(drop=True)


def rate(wrong: pd.DataFrame, col: str) -> dict:
    if wrong.empty:
        return {"mean": np.nan, "lo": np.nan, "hi": np.nan, "n_trials": 0, "n_items": 0}
    return C.bootstrap_ci(wrong, col)


def summary(trials: pd.DataFrame, avail: pd.DataFrame, verbs: pd.DataFrame) -> pd.DataFrame:
    a = avail.set_index(["base", "past"])
    w = trials[~trials.top1].copy()
    keys = list(zip(w.base_to, w.gt_label))
    for k in CRITERIA:
        w[f"on_{k}"] = [lab in a.at[key, f"_set_{k}"] for lab, key in zip(w.predicted_label, keys)]
        w[f"avail_{k}"] = [a.at[key, f"avail_{k}"] for key in keys]
    pp = w.predicted_pron.fillna("")
    w["base_plus_td_t4"] = [any(p == f"{b} {e}" for e in TD_ENDINGS) for p, b in zip(pp, w.base_to_pron)]
    w["ends_td"] = pp.str.split().str[-1].isin(["T", "D"])  # as in 03_summarize (the paper's 66%)

    cells = [(m, e, d) for (m, e), d in w.groupby(["model", "experiment"], observed=True)]
    cells += [(m, POOLED, d[d.experiment.str.startswith("reg_to_")]) for m, d in w.groupby("model")]
    rows = []
    for model, exp, d in cells:
        vv = verbs[(verbs.model == model) & (verbs.experiment.str.startswith("reg_to_") if exp == POOLED
                                             else verbs.experiment == exp)].drop_duplicates(["base", "past"])
        all_trials = trials[(trials.model == model) & (trials.experiment.str.startswith("reg_to_") if exp == POOLED
                                                       else trials.experiment == exp)]
        r = {"model": model, "experiment": exp, "n_target_pairs": len(vv), "n_target_verbs": vv.base.nunique(),
             "n_trials": len(all_trials), "n_wrong": len(d)}
        t4 = rate(d, "base_plus_td_t4")
        e = rate(d, "ends_td")
        r |= {"share_wrong_base_plus_td": t4["mean"], "share_wrong_base_plus_td_lo": t4["lo"],
              "share_wrong_base_plus_td_hi": t4["hi"],
              "share_wrong_ends_td": e["mean"], "share_wrong_ends_td_lo": e["lo"], "share_wrong_ends_td_hi": e["hi"]}
        for k in CRITERIA:
            r[f"n_pairs_avail_{k}"] = int(vv[f"avail_{k}"].sum())
            r[f"share_pairs_avail_{k}"] = vv[f"avail_{k}"].mean()
            for has, label in [(True, "avail"), (False, "unavail")]:
                dd = d[d[f"avail_{k}"] == has]
                s, et = rate(dd, f"on_{k}"), rate(dd, "ends_td")
                r |= {f"{k}_{label}_n_pairs": int((vv[f"avail_{k}"] == has).sum()), f"{k}_{label}_n_wrong": len(dd),
                      f"{k}_{label}_share_wrong_regularized": s["mean"],
                      f"{k}_{label}_share_wrong_regularized_lo": s["lo"],
                      f"{k}_{label}_share_wrong_regularized_hi": s["hi"],
                      f"{k}_{label}_share_wrong_ends_td": et["mean"],
                      f"{k}_{label}_share_wrong_ends_td_lo": et["lo"],
                      f"{k}_{label}_share_wrong_ends_td_hi": et["hi"]}
        rows.append(r)
    out = pd.DataFrame(rows)
    out["note"] = ("misses only; rates trial-weighted, CIs resample target base verbs (2,000, seed 0); "
                   "the 'unavail' regularization rate is 0 by construction (a miss can only land on a word that "
                   "exists); ends_td = the guess's pronunciation ends in T or D, as in t4")
    order = {e: i for i, e in enumerate(EXPERIMENTS + [POOLED])}
    return out.sort_values(["experiment", "model"], key=lambda s: s.map(order) if s.name == "experiment" else s) \
        .reset_index(drop=True)


def check_against_t4(s: pd.DataFrame):
    """The overall share must equal the committed t4 value (the paper's 6%) wherever t4 has the cell."""
    t4 = pd.read_csv(P.MAIN_TABLES / "t4_overreg_proxy.csv")
    m = s.merge(t4, on=["model", "experiment"], suffixes=("", "_t4"))
    assert len(m) >= 6, f"expected at least 6 shared cells with t4, got {len(m)}"
    for ours, theirs in [("n_wrong", "n_wrong_t4"), ("share_wrong_base_plus_td", "share_base_plus_td"),
                         ("share_wrong_base_plus_td_lo", "share_base_plus_td_lo"),
                         ("share_wrong_ends_td", "share_ends_td"), ("share_wrong_ends_td_hi", "share_ends_td_hi")]:
        bad = m[~np.isclose(m[ours].astype(float), m[theirs].astype(float), rtol=0, atol=1e-12)]
        assert bad.empty, f"{ours} differs from t4:\n{bad[['model', 'experiment', ours, theirs]]}"
    print(f"check: n_wrong and the base + t/d share equal t4_overreg_proxy.csv in all {len(m)} shared cells")


def main(args):
    P.configure(run_log=args.run_log or P.FINAL_RUN_LOG)
    start = datetime.now()
    trials = pd.read_parquet(P.MAIN_DATA / "trials.parquet")
    trials["experiment"] = trials.experiment.astype(str)
    trials = trials[trials.experiment.isin(EXPERIMENTS)].copy()
    prons = pd.read_parquet(P.MAIN_DATA / "label_pron.parquet")
    classes = pd.read_csv(P.CLASSES_CSV, keep_default_na=False)
    assert len(prons) == 32046, len(prons)
    # trials.parquet does not keep the target's base pronunciation; 03 merges it from the classes the same way
    bp = classes.set_index(["base", "inflected"]).base_pron.rename("base_to_pron")
    trials = trials.merge(bp, left_on=["base_to", "gt_label"], right_index=True, how="left", validate="m:1")
    assert trials.base_to_pron.notna().all()

    targets = classes[classes.past_class.isin(P.IRREGULAR_CLASSES)].rename(
        columns={"inflected": "past", "past_class": "target_class"})
    used = set(zip(trials.base_to, trials.gt_label))
    targets = targets[[(b, p) in used for b, p in zip(targets.base, targets.past)]]
    assert len(targets) == len(used), (len(targets), len(used))
    avail = availability(targets, prons, classes)
    verbs = per_verb(trials, avail)
    s = summary(trials, avail, verbs)
    check_against_t4(s)

    out = Path(args.out_dir) if args.out_dir else P.FINAL_OUT / "tables"
    out.mkdir(parents=True, exist_ok=True)
    verbs.to_csv(out / "t8_vocab_availability.csv", index=False)
    s.to_csv(out / "t8_vocab_availability_summary.csv", index=False)

    show = s[["model", "experiment", "n_target_pairs", "n_wrong", "share_wrong_base_plus_td",
              "share_pairs_avail_pron_predicted", "share_pairs_avail_pron_any_td", "share_pairs_avail_spelling",
              "pron_any_td_avail_share_wrong_regularized", "pron_any_td_avail_share_wrong_regularized_lo",
              "pron_any_td_avail_share_wrong_regularized_hi", "spelling_avail_share_wrong_regularized"]]
    print(C.md_table(show.round(3), index=False))
    reg = avail[avail.avail_pron_any_td | avail.avail_spelling]
    print(f"\n{len(reg)} of {len(avail)} irregular target pairs have a regularization by pronunciation or spelling:")
    print(C.md_table(reg[["target_class", "base", "past", "forms_pron_any_td", "forms_spelling",
                          "doublet_vbd_of_base"]], index=False))
    P.log_run("python scripts/past_tense/08_vocab_availability.py" + "".join(f" {a}" for a in sys.argv[1:]),
              start, datetime.now(),
              f"t8_vocab_availability.csv ({len(verbs)} rows) and _summary.csv; base + t/d shares equal t4; "
              f"{int(avail.avail_pron_any_td.sum())} of {len(avail)} irregular targets have a pronunciation match")
    print("wrote", (out / "t8_vocab_availability.csv").as_posix(), "and _summary.csv")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__, formatter_class=lambda prog: __import__("argparse").RawDescriptionHelpFormatter(prog))
    p.add_argument("--run-log", default=None,
                   help=f"append the run-log row here (default: {P.FINAL_RUN_LOG.relative_to(P.REPO_ROOT).as_posix()})")
    p.add_argument("--out-dir", default=None,
                   help="write the two tables here (default: outputs/final/tables; reproduce_paper.ipynb uses its own folder)")
    main(p.parse_args())
