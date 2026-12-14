"""
Step 3 of the regular-ending false friends (was cross2.py, which exec'd the first half of analyze.py; that setup is
now in ff_common.py): a false-friend step with one ending applied to real regular verbs with each ending, next to a
real step from a verb with any ending. Writes ff_cross_endings.csv.

    python scripts/false_friends/regular_endings/03_cross_endings.py [--reference outputs/past_tense_ff]
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ff_common as F  # noqa: E402


def main(args):
    reg_allo, zmap, res = F.regular_allomorphs(), F.zero_maps(), F.october_results()
    keep = F.kept_pairs(F.reviewed_items())
    S = F.Summary()
    for model in ["Word", "Wav2Vec"]:
        R = res[res.model == model]
        for es in ["D", "T", "IH D"]:
            for et in ["D", "T", "IH D"]:
                d = R[R.experiment == f"VBD-FF-{es}-to-VBD_{et}"]
                d = d[[(b, i) in keep for b, i in zip(d.base_from, d.inflected_from)]]
                d = d[[reg_allo.get((b, g)) == et for b, g in zip(d.base_to, d.gt_label)]]
                d = d.assign(zero=[zmap[model].get((b, g)) for b, g in zip(d.base_to, d.gt_label)])
                S.add(d, model, es, f"FF src -> real {F.ENDS[et]}", "false friend")
            # real any-ending source to this target ending (October 'regular' experiment)
            d = R[(R.experiment == "regular") & (R.group0 == "VBD")]
            d = d[[reg_allo.get((b, i)) is not None for b, i in zip(d.base_from, d.inflected_from)]]
            d = d[[reg_allo.get((b, g)) == es for b, g in zip(d.base_to, d.gt_label)]]
            d = d.assign(zero=[zmap[model].get((b, g)) for b, g in zip(d.base_to, d.gt_label)])
            S.add(d, model, es, f"real any-ending src -> real {F.ENDS[es]}", "real verb")
    s = S.frame()
    F.write_csv(s, args.out_dir, "ff_cross_endings.csv", args.reference)
    print(s[["model", "ending", "direction", "n_trials", "n_targets", "top1", "no_step", "gain", "gain_lo", "gain_hi"]]
          .round(2).to_string(index=False))


if __name__ == "__main__":
    main(F.parser(__doc__, token_means=False).parse_args())
