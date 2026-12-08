"""
Step 4 of the regular-ending false friends (was align.py): offset alignment, type level, Word space. Cosine between
each pair's offset (mean past or false-friend vector - mean base vector, unit-length type vectors as the analogy test
uses) and the mean offset of the real regular verbs with the same ending (leave-one-out for real pairs); also the
offset length. Writes ff_offset_alignment.csv.

    python scripts/false_friends/regular_endings/04_offset_alignment.py [--reference outputs/past_tense_ff]
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ff_common as F  # noqa: E402


def main(args):
    space = F.TokenSpace(args.work_dir, args.token_means)
    li = space.li
    items = F.reviewed_items()
    v = pd.read_csv(F.CLASSES_CSV, keep_default_na=False)
    reg = v[(v.past_class == "regular")]
    Mn, _ = space.type_means()  # cosine space, as the analogy test uses
    off = lambda b, p: Mn[li[p]] - Mn[li[b]]  # noqa: E731
    rows = []
    for e in ["D", "T", "IH D"]:
        R = reg[reg.allomorph == e]
        O = np.array([off(b, p) for b, p in zip(R.base, R.inflected)])
        tot = O.sum(0)
        for (b, p), o in zip(zip(R.base, R.inflected), O):
            m = (tot - o) / (len(O) - 1)
            rows.append({"ending": e, "kind": "real verb", "pair": f"{b}>{p}",
                         "cos": o @ m / np.linalg.norm(o) / np.linalg.norm(m), "len": np.linalg.norm(o)})
        m = tot / len(O)
        for b, f in zip(*[items[(items.ending == e) & items.keep][c] for c in ("base", "ff")]):
            o = off(b, f)
            rows.append({"ending": e, "kind": "false friend", "pair": f"{b}>{f}",
                         "cos": o @ m / np.linalg.norm(o) / np.linalg.norm(m), "len": np.linalg.norm(o)})
    d = pd.DataFrame(rows)
    F.write_csv(d, args.out_dir, "ff_offset_alignment.csv", args.reference)
    print(d.groupby(["ending", "kind"]).agg(n=("cos", "size"), cos_median=("cos", "median"),
                                            len_median=("len", "median")).round(2))
    print(d[d.kind == "false friend"].sort_values("cos", ascending=False).round(2).to_string(index=False))


if __name__ == "__main__":
    main(F.parser(__doc__).parse_args())
