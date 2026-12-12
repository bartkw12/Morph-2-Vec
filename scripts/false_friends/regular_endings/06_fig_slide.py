"""
Step 6 of the regular-ending false friends (was fig_ff.py): the final presentation's slide figure. It is not a figure
of the paper. Reads ff_cross_endings.csv and ff_homophones.csv from the output folder; writes
fig_false_friends_slide.{png,pdf} there. The pair counts per ending, hard-coded in the original (9 / 33 / 4), are now
counted from the reviewed item list.

    python scripts/false_friends/regular_endings/06_fig_slide.py
"""

from pathlib import Path
import sys

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ff_common as F  # noqa: E402

REAL, FF, INK, GRID = "#0072B2", "#D55E00", "#222222", "#e6e6e6"


def main(args):
    OUT = args.out_dir
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.linewidth": 0.8, "savefig.dpi": 200})
    c = pd.read_csv(OUT / "ff_cross_endings.csv")
    h = pd.read_csv(OUT / "ff_homophones.csv")
    items = F.reviewed_items()
    n = items[items.keep].groupby("ending").size()
    print("kept pairs per ending:", n.to_dict(), "(the original slide said D 9, T 33, IH D 4)")
    w = c[c.model == "Word"]
    groups = [("[d]", f"[d] targets\nFF: coal → cold\n({n.get('D', 0)} pairs)"),
              ("[t]", f"[t] targets\nFF: way → weight\n({n.get('T', 0)} pairs)"),
              ("[ɪd]", f"[ɪd] targets\nFF: rap → rapid\n({n.get('IH D', 0)} pairs)")]
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.3, 5.2), gridspec_kw={"width_ratios": [1.35, 1]})
    x = np.arange(3); bw = 0.36
    for j, (kind, col, lab) in enumerate([("real", REAL, "Step from a real verb (walk → walked)"),
                                          ("ff", FF, "Step from a false friend")]):
        vals = []
        for e, _ in groups:
            if kind == "real":
                r = w[(w.direction == f"real any-ending src -> real {e}")].iloc[0]
            else:
                r = w[(w.direction == f"FF src -> real {e}") & (w.ending == e)].iloc[0]
            vals.append(r)
        g = np.array([r.gain for r in vals]) * 100
        lo = np.array([r.gain_lo for r in vals]) * 100; hi = np.array([r.gain_hi for r in vals]) * 100
        xs = x + (j - 0.5) * bw
        bars = a.bar(xs, g, bw * 0.92, color=col, label=lab, yerr=[g - lo, hi - g], capsize=3,
                     error_kw={"lw": 1, "ecolor": INK})
        if kind == "ff":
            bars[2].set_hatch("///"); bars[2].set_edgecolor("white")
        for xx, gg, ll, hh in zip(xs, g, lo, hi):
            a.text(xx, (hh + 2) if gg >= 0 else (ll - 2), f"{gg:+.0f}".replace("-", "−"), ha="center",
                   va="bottom" if gg >= 0 else "top", fontsize=12, color=INK)
    a.axhline(0, color=INK, lw=1)
    a.set_xticks(x, [l for _, l in groups], fontsize=11.5)
    a.set_ylim(-48, 48); a.set_ylabel("Gain in top-1 over no step (points)")
    a.yaxis.grid(True, color=GRID, lw=0.8); a.set_axisbelow(True)
    a.legend(loc="upper left", bbox_to_anchor=(-0.02, -0.27), frameon=False, fontsize=11.5, ncol=2, columnspacing=1.0)
    a.set_title("False-friend steps help only if they sound like a real past", loc="left", fontsize=14, fontweight="bold")
    # panel b: homophones, dumbbell
    h = h.sort_values("align_past")
    y = np.arange(len(h))
    for yy, (_, r) in zip(y, h.iterrows()):
        b.plot([r.align_ff, r.align_past], [yy, yy], color="#bbbbbb", lw=2, zorder=1)
    b.scatter(h.align_past, y, s=110, color=REAL, zorder=3, label="past tense (missed)", edgecolor="white", lw=1.5)
    b.scatter(h.align_ff, y, s=110, color=FF, zorder=3, label="same-sounding non-past (mist)", edgecolor="white", lw=1.5)
    b.set_yticks(y, [f"{r.base}: {r.past} / {r.false_friend}" for _, r in h.iterrows()], fontsize=12)
    b.axvline(0, color=INK, lw=1)
    b.set_xlim(-0.4, 1.0); b.set_xticks([-0.25, 0, 0.25, 0.5, 0.75, 1.0]); b.set_xlabel("Alignment with the regular [t] step (cosine)")
    b.xaxis.grid(True, color=GRID, lw=0.8); b.set_axisbelow(True)
    b.legend(loc="upper left", bbox_to_anchor=(-0.02, -0.13), frameon=False, fontsize=11.5, ncol=2, handletextpad=0.2, columnspacing=1.0)
    b.set_title("Same sound, different alignment", loc="left", fontsize=14, fontweight="bold")
    b.spines["left"].set_visible(False); b.tick_params(axis="y", length=0)
    fig.text(0.01, 0.015, "Word space (probe), layer 8, train-clean-100. Left: existing October runs, regular-verb targets only; "
             "bars = top-1 minus how often the past is already nearest its base; 95% CIs over target verbs. "
             "A random step scores −28 to −57.\nHatched: 4 pairs, descriptive. Right: word-type averages; "
             "cosine between each offset and the mean offset of the other real [t] verbs.", fontsize=10, color="#555555", va="top")
    fig.subplots_adjust(left=0.06, right=0.98, top=0.93, bottom=0.37, wspace=0.42)
    fig.savefig(OUT / "fig_false_friends_slide.png", bbox_inches="tight", pad_inches=0.1)
    fig.savefig(OUT / "fig_false_friends_slide.pdf", bbox_inches="tight", pad_inches=0.1)
    print("wrote", OUT / "fig_false_friends_slide.png", "and .pdf")


if __name__ == "__main__":
    main(F.parser(__doc__, token_means=False).parse_args())
