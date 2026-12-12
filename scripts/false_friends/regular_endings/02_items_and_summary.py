"""
Step 2 of the regular-ending false friends (was analyze.py): the item list and the main summary.

ff_items.csv   every past-tense false-friend pair of the October runs (experiments VBD-FF-*), with keep / reason from
               the rules in ff_items.py and the Word-space no-step rank of each pair. The rules are regenerated here
               and must give exactly the reviewed list in results/false_friends/ff_items.csv (ending, base, ff, keep,
               reason); any difference stops the script. The reviewed list is then the one used.
ff_summary.csv per space x ending ([d], [t], [ɪd]): top-1, no-step and gain with CIs over target verbs for
               (1) a real regular step -> real regular past, (2) a false-friend step -> real regular past,
               (3) a real step -> false-friend target, (4) a random-pair step -> real regular past (midpoint run).

    python scripts/false_friends/regular_endings/02_items_and_summary.py [--reference outputs/past_tense_ff]
"""

from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ff_common as F  # noqa: E402
from ff_items import judge  # noqa: E402


def build_items(res: pd.DataFrame) -> pd.DataFrame:
    ff = res[res.experiment.str.contains("VBD-FF")]
    pairs = pd.concat([
        ff[ff.inflection_from.str.contains("FF")][["inflection_from", "base_from", "inflected_from"]].set_axis(["e", "base", "ff"], axis=1),
        ff[ff.inflection_to.str.contains("FF")][["inflection_to", "base_to", "gt_label"]].set_axis(["e", "base", "ff"], axis=1),
    ]).drop_duplicates()
    pairs["ending"] = pairs.e.str.replace("VBD-FF-", "")
    pairs[["keep", "reason"]] = [judge(b, f) for b, f in zip(pairs.base, pairs.ff)]
    return pairs[["ending", "base", "ff", "keep", "reason"]].sort_values(["ending", "keep", "base"], ascending=[True, False, True])


def check_against_reviewed(items: pd.DataFrame) -> pd.DataFrame:
    rev = F.reviewed_items()
    cols = ["ending", "base", "ff", "keep", "reason"]
    a = items[cols].reset_index(drop=True).astype(str)
    b = rev[cols].reset_index(drop=True).astype(str)
    if not a.equals(b):
        m = a.merge(b, how="outer", indicator=True)
        raise SystemExit("the rules in ff_items.py no longer give the reviewed list "
                         f"{F.REVIEWED_ITEMS}:\n{m[m._merge != 'both']}")
    print(f"items: the rules give exactly the reviewed list ({len(rev)} pairs, {int(rev.keep.sum())} kept)")
    return rev


def main(args):
    space = F.TokenSpace(args.work_dir, args.token_means)
    reg_allo, zmap, res = F.regular_allomorphs(), F.zero_maps(), F.october_results()

    # ---- item list: regenerate from the rules, check against the reviewed list, then use the reviewed list
    items = build_items(res)
    rev = check_against_reviewed(items)
    items = rev[["ending", "base", "ff", "keep", "reason"]].copy()
    keep = F.kept_pairs(items)

    # no-step for false-friend pairs (Word only: raw wav2vec would need the 52 GB hidden states)
    items["zero_rank_word"] = [space.zero_offset(b, f)[0] for b, f in zip(items.base, items.ff)]
    items["zero_top1_word"] = items.zero_rank_word == 0
    n_diff = int((items.zero_rank_word.to_numpy() != rev.zero_rank_word.to_numpy()).sum())
    print(f"no-step ranks: {n_diff} of {len(items)} differ from the reviewed list")
    F.write_csv(items, args.out_dir, "ff_items.csv", args.reference)

    S = F.Summary()
    for model in ["Word", "Wav2Vec"]:
        R = res[res.model == model]
        for e in ["D", "T", "IH D"]:
            is_tgt = lambda d: [reg_allo.get((b, g)) == e for b, g in zip(d.base_to, d.gt_label)]  # noqa: E731
            # (1) real regular step -> real regular past, same ending (October 'regular' experiment)
            d = R[(R.experiment == "regular") & (R.group0 == "VBD")]
            d = d[[reg_allo.get((b, i)) == e for b, i in zip(d.base_from, d.inflected_from)]]
            d = d[is_tgt(d)].assign(zero=lambda x: [zmap[model].get((b, g)) for b, g in zip(x.base_to, x.gt_label)])
            S.add(d, model, e, "step applied to real regular verbs", "real verb (walk : walked)")
            # (2) false-friend step -> real regular past, same ending
            d = R[R.experiment == f"VBD-FF-{e}-to-VBD_{e}"]
            d = d[[(b, i) in keep for b, i in zip(d.base_from, d.inflected_from)]]
            d = d[is_tgt(d)].assign(zero=lambda x: [zmap[model].get((b, g)) for b, g in zip(x.base_to, x.gt_label)])
            S.add(d, model, e, "step applied to real regular verbs", "false friend (coal : cold)")
            # (3) real regular step -> false-friend target, same ending
            d = R[R.experiment == f"VBD_{e}-to-VBD-FF-{e}"]
            d = d[[reg_allo.get((b, i)) == e for b, i in zip(d.base_from, d.inflected_from)]]
            d = d[[(b, g) in keep for b, g in zip(d.base_to, d.gt_label)]]
            if model == "Word":
                zf = {(b, f): z for b, f, z in zip(items.base, items.ff, items.zero_top1_word)}
                d = d.assign(zero=[zf.get((b, g)) for b, g in zip(d.base_to, d.gt_label)])
            S.add(d, model, e, "real step applied to false friends", "real verb (walk : walked)")

    # (4) random-step floor on regular targets, from the midpoint run
    t = pd.read_parquet(F.PT / "data/trials.parquet")
    t = t[t.experiment.astype(str) == "random_to_reg"]
    for model in ["Word", "Wav2Vec"]:
        for e in ["D", "T", "IH D"]:
            d = t[(t.model == model)]
            d = d[[reg_allo.get((b, g)) == e for b, g in zip(d.base_to, d.gt_label)]].copy()
            d = d.assign(zero=[zmap[model].get((b, g)) for b, g in zip(d.base_to, d.gt_label)])
            S.add(d, model, e, "step applied to real regular verbs", "random pair (table : river)")

    s = S.frame()
    F.write_csv(s, args.out_dir, "ff_summary.csv", args.reference)
    pd.set_option("display.width", 250)
    print(items.groupby(["ending", "keep"]).size())
    print(s.round(3).to_string(index=False))


if __name__ == "__main__":
    main(F.parser(__doc__).parse_args())
