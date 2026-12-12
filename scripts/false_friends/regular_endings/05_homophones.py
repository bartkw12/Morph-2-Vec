"""
Step 5 of the regular-ending false friends (was homophone.py): homophone check, Word space, type level. Same base,
same sound, one word is the past tense and one is not (miss: missed vs mist). Compares how well each offset aligns
with the mean real [t] offset, and how close the two word vectors are. Writes ff_homophones.csv.

    python scripts/false_friends/regular_endings/05_homophones.py [--reference outputs/past_tense_ff]
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ff_common as F  # noqa: E402

TRIPLES = [("miss", "missed", "mist"), ("pass", "passed", "past"), ("guess", "guessed", "guest"),
           ("chase", "chased", "chaste"), ("mass", "massed", "mast"), ("track", "tracked", "tract")]


def main(args):
    space = F.TokenSpace(args.work_dir, args.token_means)
    li = space.li
    v = pd.read_csv(F.CLASSES_CSV, keep_default_na=False)
    Mn, cnt = space.type_means()
    off = lambda b, p: Mn[li[p]] - Mn[li[b]]  # noqa: E731
    cos = lambda a, b: a @ b / np.linalg.norm(a) / np.linalg.norm(b)  # noqa: E731
    R = v[(v.past_class == "regular") & (v.allomorph == "T")]
    rows = []
    for b, p, f in TRIPLES:
        if not all(w in li for w in (b, p, f)):
            print("missing", b, p, f)
            continue
        others = [(x, y) for x, y in zip(R.base, R.inflected) if x != b]
        m = np.mean([off(x, y) for x, y in others], axis=0)
        sims = Mn @ Mn[li[p]]
        rank_f = int((sims > sims[li[f]]).sum()) - 1  # neighbours of the past form closer than the false friend (minus itself)
        rows.append({"base": b, "past": p, "false_friend": f, "tokens": f"{int(cnt[li[b]])}/{int(cnt[li[p]])}/{int(cnt[li[f]])}",
                     "align_past": cos(off(b, p), m), "align_ff": cos(off(b, f), m),
                     "cos_past_ff": float(Mn[li[p]] @ Mn[li[f]]), "ff_rank_among_past_neighbours": rank_f})
    d = pd.DataFrame(rows)
    F.write_csv(d, args.out_dir, "ff_homophones.csv", args.reference)
    print(d.round(2).to_string(index=False))


if __name__ == "__main__":
    main(F.parser(__doc__).parse_args())
