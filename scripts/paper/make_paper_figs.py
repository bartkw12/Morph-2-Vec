"""
The paper's figures made from this repo's tables (CogSci format: serif, 3.25 in column, 6.9 in full width).

    fig2_same_class_top1             paper Figure 2: same-class analogies, top-1 (outputs/feasibility/tables/table9)
    fig3_regular_step_to_irregular   paper Figure 3: the regular step applied to each verb class, (a) top-1 with the
                                     random-pair floor and the no-step baseline, (b) step minus no step
                                     (outputs/past_tense/tables/t1, t7)
    extra_overregularization         not in the paper: wrong guesses ending in [t]/[d] (t4)
    extra_reproduction_agreement     not in the paper: our mean ranks against Gauthier et al. (2025) (table4)

Figure 1 (layer sweep) and Figure 4 (vowel-change false friends) come from Tanya's and Nigel's code.
Ported from the package's paper_figures/make_paper_figs.py, which wrote the same plots as fig1_, fig2_, fig3_ and
figR_; only the arguments and the file names changed.

    python scripts/paper/make_paper_figs.py [--root <repo or share bundle>] [--out-dir paper/figures]
                                           [--pt-tables <folder>] [--fe-tables <folder>]
"""

from argparse import ArgumentParser, RawDescriptionHelpFormatter
from pathlib import Path
import sys

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "feasibility"))
import common as C  # noqa: E402

p = ArgumentParser(description=__doc__, formatter_class=RawDescriptionHelpFormatter)
p.add_argument("--root", type=Path, default=C.ROOT, help="repo root or share bundle with outputs/ (default %(default)s)")
p.add_argument("--out-dir", type=Path, default=C.REPO_ROOT / "paper/figures", help="default %(default)s")
p.add_argument("--pt-tables", type=Path, default=None,
               help="past-tense tables (default <root>/outputs/past_tense/tables; reproduce_paper.ipynb passes its rebuilt ones)")
p.add_argument("--fe-tables", type=Path, default=None, help="October-run tables (default <root>/outputs/feasibility/tables)")
args = p.parse_args()
D, OUT = args.root, args.out_dir
OUT.mkdir(parents=True, exist_ok=True)

PT = args.pt_tables or f"{D}/outputs/past_tense/tables"; FE = args.fe_tables or f"{D}/outputs/feasibility/tables"
COLORS = {"Word": "#0072B2", "Wav2Vec": "#E69F00"}; GREY = "#8c8c8c"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "Times"],
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300, "lines.linewidth": 0.8,
})
COL, FULL = 3.25, 6.9


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(f"{OUT}/{name}.png", bbox_inches="tight", pad_inches=0.02, dpi=300)
    plt.close(fig)
    print("wrote", OUT / f"{name}.pdf", "and .png")


def ygrid(ax):
    ax.yaxis.grid(True, color="#e6e6e6", lw=0.5); ax.set_axisbelow(True)


# ---------------- paper Figure 2: same-class analogies (table 9)
t9 = pd.read_csv(f"{FE}/table9_regular_vs_irregular.csv")
conds = [("plural NNS regular", "plural -s"), ("3sg VBZ regular", "verb -s"),
         ("past regular (auto-class regular only)", "regular\npast"),
         ("past irregular (no modals, be, homographs)", "irregular\n→ irregular"),
         ("random pair (→ NNS / VBZ)", "random\npair")]
fig, ax = plt.subplots(figsize=(COL, 1.9))
w = 0.38; x = np.arange(len(conds))
for i, m in enumerate(["Word", "Wav2Vec"]):
    s = t9[t9.model == m].set_index("condition")
    v = np.array([s.loc[c, "top1"] for c, _ in conds]); lo = np.array([s.loc[c, "top1_lo"] for c, _ in conds]); hi = np.array([s.loc[c, "top1_hi"] for c, _ in conds])
    xs = x + (i - 0.5) * w
    ax.bar(xs, v, w * 0.95, color=COLORS[m], label=m, yerr=[v - lo, hi - v], capsize=1.5, error_kw={"lw": 0.6, "capthick": 0.6})
    for xx, vv, hh in zip(xs, v, hi):
        ax.text(xx, hh + 0.02, f"{vv:.2f}".lstrip("0"), ha="center", va="bottom", fontsize=6.5)
ax.set_xticks(x, [l for _, l in conds]); ax.set_ylim(0, 1.05); ax.set_ylabel("Top-1 accuracy")
ax.legend(frameon=False, ncol=2, loc="upper right", bbox_to_anchor=(1.0, 1.12), handlelength=1, columnspacing=1)
ax.tick_params(axis="x", length=0); ygrid(ax)
save(fig, "fig2_same_class_top1")

# ---------------- paper Figure 3: regular step to each class, (a) accuracy, (b) step minus no-step
t1 = pd.read_csv(f"{PT}/t1_transfer_summary.csv"); t7 = pd.read_csv(f"{PT}/t7_zero_offset.csv")
classes = [("regular", "regular", "walked, played"), ("semi_regular", "semi-regular", "kept, felt"),
           ("devoicing", "devoicing", "sent, built"), ("vowel_change", "vowel change", "sang, took"),
           ("suppletive", "suppletive", "went, was")]
small = {"devoicing", "suppletive"}
fig, (a, b) = plt.subplots(1, 2, figsize=(FULL, 2.2), gridspec_kw={"width_ratios": [1.6, 1], "wspace": 0.25})
x = np.arange(len(classes)); w = 0.38
for i, m in enumerate(["Word", "Wav2Vec"]):
    xs = x + (i - 0.5) * w
    for j, (k, _, _) in enumerate(classes):
        r = t1[(t1.model == m) & (t1.experiment == f"reg_to_{'reg' if k=='regular' else k}")].iloc[0]
        fl = t1[(t1.model == m) & (t1.experiment == f"random_to_{'reg' if k=='regular' else k}")].iloc[0]
        z = t7[(t7.model == m) & (t7.target_class == k)].iloc[0]
        hatch = "////" if k in small else None
        a.bar(xs[j], r.top1, w * 0.95, color=COLORS[m], alpha=0.55 if k in small else 1, hatch=hatch, edgecolor="white", lw=0,
              yerr=[[r.top1 - r.top1_lo], [r.top1_hi - r.top1]], capsize=1.5, error_kw={"lw": 0.6, "capthick": 0.6})
        a.plot([xs[j] - w * 0.45, xs[j] + w * 0.45], [fl.top1] * 2, color=GREY, lw=2, solid_capstyle="butt", zorder=3)
        a.plot(xs[j], z.zero_offset_top1, marker="D", ms=4, mfc="white", mec="black", mew=0.8, zorder=4)
        a.text(xs[j], r.top1_hi + 0.02, f"{r.top1:.2f}".lstrip("0") if r.top1 > 0 else "0", ha="center", va="bottom", fontsize=6.5)
        # panel b
        d, dl, dh = z.step_minus_zero, z.diff_lo, z.diff_hi
        b.bar(xs[j], d, w * 0.95, color=COLORS[m], alpha=0.55 if k in small else 1, hatch=hatch, edgecolor="white", lw=0,
              yerr=[[d - dl], [dh - d]], capsize=1.5, error_kw={"lw": 0.6, "capthick": 0.6})
nverb = {k: int(t1[(t1.model == "Word") & (t1.experiment == f"reg_to_{'reg' if k=='regular' else k}")].n_target_verbs.iloc[0]) for k, _, _ in classes}
labels = [f"{n}\n({ex})\n{nverb[k]} verbs" for k, n, ex in classes]
a.set_xticks(x, labels); a.tick_params(axis="x", length=0, labelsize=6.8)
a.set_ylim(0, 1.0); a.set_ylabel("Top-1 accuracy"); ygrid(a)
a.set_title("(a) Regular step applied to each verb class", fontsize=8, loc="left")
handles = [Patch(color=COLORS["Word"], label="Word"), Patch(color=COLORS["Wav2Vec"], label="Wav2Vec"),
           Line2D([], [], color=GREY, lw=2, label="random-pair floor"),
           Line2D([], [], marker="D", ls="", ms=4, mfc="white", mec="black", label="no step (base alone)")]
a.legend(handles=handles, frameon=False, ncol=2, loc="upper right", fontsize=7, handlelength=1.2, columnspacing=1)
b.axhline(0, color="black", lw=0.6)
b.set_xticks(x, ["regular", "semi-\nregular", "devoic-\ning", "vowel\nchange", "supple-\ntive"]); b.tick_params(axis="x", length=0, labelsize=7)
b.set_ylabel("Step − no step (top-1)"); b.set_ylim(-0.55, 0.45); ygrid(b)
b.set_title("(b) What the step adds beyond the base alone", fontsize=8, loc="left")
save(fig, "fig3_regular_step_to_irregular")

# ---------------- extra (not in the paper): over-regularization proxy
t4 = pd.read_csv(f"{PT}/t4_overreg_proxy.csv")
fig, ax = plt.subplots(figsize=(COL, 1.7))
groups = [("reg_to_vowel_change", "regular step"), ("random_to_vowel_change", "random step")]
x = np.arange(2); w = 0.38
for i, m in enumerate(["Word", "Wav2Vec"]):
    xs = x + (i - 0.5) * w
    for j, (e, _) in enumerate(groups):
        r = t4[(t4.model == m) & (t4.experiment == e)].iloc[0]
        ax.bar(xs[j], r.share_ends_td, w * 0.95, color=COLORS[m], label=m if j == 0 else None,
               yerr=[[r.share_ends_td - r.share_ends_td_lo], [r.share_ends_td_hi - r.share_ends_td]], capsize=1.5, error_kw={"lw": 0.6, "capthick": 0.6})
        ax.text(xs[j], r.share_ends_td_hi + 0.02, f"{r.share_ends_td*100:.0f}%", ha="center", va="bottom", fontsize=6.5)
base = t4.lexicon_share_ends_td_tokens.iloc[0]
ax.axhline(base, color=GREY, ls="--", lw=0.8); ax.text(0.5, base + 0.015, f"all words: {base*100:.0f}%", ha="center", va="bottom", fontsize=6.5, color="#555555")
ax.set_xticks(x, [g for _, g in groups]); ax.tick_params(axis="x", length=0)
ax.set_ylim(0, 0.85); ax.set_ylabel("Wrong guesses ending\nin [t] or [d]"); ygrid(ax)
ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
ax.legend(frameon=False, ncol=2, loc="upper right", handlelength=1)
save(fig, "extra_overregularization")

# ---------------- extra (not in the paper): reproduction agreement
t4r = pd.read_csv(f"{FE}/table4_reproduction_agreement.csv")
fig, ax = plt.subplots(figsize=(COL, 2.3))
lim = (0.006, 200); xx = np.logspace(np.log10(lim[0]), np.log10(lim[1]), 50)
ax.fill_between(xx, xx / 2, xx * 2, color="#eeeeee", lw=0, label="within 2×")
ax.plot(xx, xx, color="black", lw=0.6)
for m in ["Word", "Wav2Vec"]:
    for f, mk in [("Fig. 3", "s"), ("Fig. 4", "o")]:
        s = t4r[(t4r.model == m) & (t4r.figure == f)]
        ax.scatter(s.paper, s.ours, s=12 if mk == "o" else 18, marker=mk, color=COLORS[m], edgecolor="white", lw=0.3, label=f"{m}, paper {f}", zorder=3)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal")
ax.set_xlabel("Mean rank, Gauthier et al. (2025)"); ax.set_ylabel("Mean rank, our reproduction")
ax.legend(frameon=False, fontsize=6.5, loc="upper left", handletextpad=0.3, borderaxespad=0.1)
save(fig, "extra_reproduction_agreement")
print("ok")
