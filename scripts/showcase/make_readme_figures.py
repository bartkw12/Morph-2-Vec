"""
Two images that present the project; neither is in the paper.

    docs/figures/how_it_works.png     README, "How it works": from audio to word vectors, and the analogy test.
                                      A drawing. The point coordinates in the right panel are MADE UP to show the
                                      vector arithmetic; they are not data, and the image says so.
    docs/figures/social_preview.png   1280 x 640 px, for GitHub's social preview (Settings -> General): a simplified
                                      Figure 3a (Word probe only, no confidence intervals). Its values are read from
                                      outputs/past_tense/tables/t1_transfer_summary.csv (the regular step) and
                                      t7_zero_offset.csv (no step), as in scripts/paper/make_paper_figs.py.

Needs matplotlib only (CPU, a few seconds):

    python scripts/showcase/make_readme_figures.py [--out-dir docs/figures]
"""

from argparse import ArgumentParser, RawDescriptionHelpFormatter
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
TABLES = REPO / "outputs/past_tense/tables"
BLUE, ORANGE, GREY = "#0072B2", "#E69F00", "#8c8c8c"  # the paper's Word, Wav2Vec and grey
INK, MUTED, LINE = "#1b2333", "#59636e", "#c4c9d0"
CLASSES = [("regular", "regular", "walked, played"), ("semi_regular", "semi-regular", "kept, felt"),
           ("devoicing", "devoicing", "sent, built"), ("vowel_change", "vowel change", "sang, took"),
           ("suppletive", "suppletive", "went, was")]
FEW_VERBS = 10  # classes with fewer verbs are hatched, as in the paper's Figure 3
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                     "text.color": INK, "hatch.linewidth": 3})


def canvas(width, height):
    """A white figure whose single axes is measured in inches from the bottom left."""
    fig = plt.figure(figsize=(width, height), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1]); ax.set(xlim=(0, width), ylim=(0, height)); ax.axis("off")
    return fig, ax


def arrow(ax, start, end, color=INK, **kw):
    ax.add_patch(FancyArrowPatch(start, end, **{"arrowstyle": "-|>", "mutation_scale": 16, "lw": 1.8, "color": color,
                                                "shrinkA": 0, "shrinkB": 0, "zorder": 2, **kw}))


def box(ax, x, y, w, h, title, note, edge=LINE, fill="#f6f8fa"):
    """A rounded box centred on x, with its bottom edge at y."""
    ax.add_patch(FancyBboxPatch((x - w / 2, y), w, h, boxstyle="round,pad=0,rounding_size=0.08", fc=fill, ec=edge, lw=1.6, zorder=3))
    ax.text(x, y + h * 0.68, title, ha="center", va="center", fontsize=13, fontweight="bold", zorder=4)
    ax.text(x, y + h * 0.29, note, ha="center", va="center", fontsize=11, color=MUTED, zorder=4)


def how_it_works(out):
    fig, ax = canvas(10.6, 5.5)

    # left: from audio to word vectors
    ax.text(0.2, 5.2, "From audio to word vectors", fontsize=15, fontweight="bold", va="center")
    mid, wide, h = 2.55, 4.7, 0.66
    y = [4.2, 3.22, 2.24, 1.26, 0.28]
    left, right, half = mid - 1.2, mid + 1.2, 2.3
    box(ax, mid, y[0], wide, h, "LibriSpeech audio", "100 hours of read English speech")
    box(ax, mid, y[1], wide, h, "wav2vec 2.0, layer 8", "one 768-number vector every 20 ms")
    box(ax, left, y[2], half, h, "Raw activations", "768 numbers, as they are", edge=ORANGE, fill="#fdf5e3")
    box(ax, right, y[2], half, h, "Word probe", "768 → 32 numbers", edge=BLUE, fill="#e6f1f8")
    box(ax, mid, y[3], wide, h, "One vector per spoken word", "the mean over the word's 20 ms frames")
    box(ax, mid, y[4], wide, h, "Word analogy", "ranked against 334,008 spoken words")
    arrow(ax, (mid, y[0]), (mid, y[1] + h))
    for x in (left, right):
        arrow(ax, (x, y[1]), (x, y[2] + h))
        arrow(ax, (x, y[2]), (x, y[3] + h))
    arrow(ax, (mid, y[3]), (mid, y[4] + h))
    ax.plot([5.3, 5.3], [0.28, 5.35], color="#e3e6ea", lw=1.2)

    # right: the analogy as vector arithmetic (made-up coordinates)
    ax.text(5.65, 5.2, "walk : walked :: play : ?", fontsize=15, fontweight="bold", va="center")
    walk, walked, play = (6.15, 1.95), (8.35, 2.55), (6.65, 3.5)
    star = (play[0] + walked[0] - walk[0], play[1] + walked[1] - walk[1]); played = (star[0] + 0.3, star[1] - 0.3)
    others = [(5.85, 2.95), (7.45, 1.75), (9.45, 1.9), (7.55, 3.05), (9.75, 2.75), (10.1, 3.55), (7.7, 4.45), (5.95, 4.3), (9.75, 4.55), (9.1, 3.1)]
    ax.scatter(*zip(*others), s=70, color="#c9cdd2", lw=0, zorder=2)
    arrow(ax, walk, walked, shrinkA=6, shrinkB=6, lw=2.2, mutation_scale=20)
    arrow(ax, play, star, shrinkA=6, shrinkB=10, lw=2.2, mutation_scale=20, linestyle=(0, (4, 2.5)))
    ax.scatter(*zip(walk, walked, play, played), s=110, color=INK, edgecolor="white", lw=1.5, zorder=4)
    ax.scatter(*star, s=420, marker="*", color="white", edgecolor=INK, lw=1.8, zorder=5)
    label = dict(fontsize=13, fontstyle="italic", zorder=6)
    ax.text(walk[0], walk[1] - 0.2, "walk", ha="center", va="top", **label)
    ax.text(walked[0] + 0.05, walked[1] - 0.2, "walked", ha="center", va="top", **label)
    ax.text(play[0], play[1] - 0.2, "play", ha="center", va="top", **label)
    ax.text(played[0] + 0.15, played[1], "played", ha="left", va="center", **label)
    ax.text(star[0], star[1] + 0.22, "prediction", ha="center", va="bottom", fontsize=12)
    slope = dict(rotation=15.3, rotation_mode="anchor", ha="center", va="bottom", fontsize=12)
    ax.text(7.2, 2.33, "the step", **slope)
    ax.text(7.68, 3.88, "same step", **slope)
    ax.text(9.6, 1.9, "other words", ha="left", va="center", fontsize=11, color=MUTED)
    ax.text(5.65, 1.12, "prediction = walked − walk + play", fontsize=12.5, va="center")
    ax.text(5.65, 0.78, "Rank: how many spoken words are closer than “played”", fontsize=12.5, va="center")
    ax.text(5.65, 0.44, "Top-1: “played” is the closest one (rank 0)", fontsize=12.5, va="center")
    ax.text(10.4, 5.2, "illustrative, not data", fontsize=10, color=GREY, ha="right", va="center")
    save(fig, out / "how_it_works.png", 170)


def read(name, **where):
    """The one row of a past-tense table that matches `where`."""
    with open(TABLES / name, encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if all(r[k] == v for k, v in where.items())]
    assert len(rows) == 1, f"{name} {where}: {len(rows)} rows, expected 1"
    return rows[0]


def social_preview(out):
    fig, ax = canvas(12.8, 6.4)  # 1280 x 640 px at 100 dpi, so 0.01 is one pixel
    ax.text(0.5, 5.68, "Morph-2-Vec: Rule or Sound Pattern?", fontsize=43, fontweight="bold", va="center")
    ax.text(0.5, 5.02, "Probing the English past tense in wav2vec 2.0", fontsize=26, color=MUTED, va="center")
    ax.text(0.5, 4.2, "How often the “add -ed” step finds the right past tense", fontsize=21, fontweight="bold", va="center")

    x0, full, thick, gap = 4.75, 7.0, 0.32, 0.56  # bars start at x0; 100% is `full` wide
    bar = dict(height=thick, color=BLUE, zorder=2)
    for i, (key, name, examples) in enumerate(CLASSES):
        y = 3.55 - i * gap
        step = read("t1_transfer_summary.csv", model="Word", experiment=f"reg_to_{'reg' if key == 'regular' else key}")
        none = read("t7_zero_offset.csv", model="Word", target_class=key)
        top1, base = float(step["top1"]), float(none["zero_offset_top1"])
        few = int(step["n_target_verbs"]) < FEW_VERBS
        ax.barh(y, top1 * full, left=x0, **bar, **(dict(hatch="//", edgecolor="white", alpha=0.6, lw=0) if few else {}))
        ax.scatter(x0 + base * full, y, marker="D", s=95, color="white", edgecolor=INK, lw=2, zorder=4)
        ax.text(x0 + max(top1, base + 0.018) * full + 0.12, y, f"{top1:.0%}", fontsize=21, fontweight="bold", va="center")
        ax.text(0.5, y, name, fontsize=21, va="center")
        ax.text(x0 - 0.3, y, examples, fontsize=18, fontstyle="italic", color=MUTED, ha="right", va="center")
        print(f"  {name}: step {top1:.3f}, no step {base:.3f}, {step['n_target_verbs']} verbs")
    ax.plot([x0, x0], [3.55 - 4 * gap - 0.28, 3.55 + 0.28], color=INK, lw=1.5, zorder=3)

    y = 0.6
    ax.barh(y, 0.32, left=0.5, height=0.24, color=BLUE)
    ax.text(0.94, y, "with the step", fontsize=17, va="center")
    ax.scatter(3.35, y, marker="D", s=95, color="white", edgecolor=INK, lw=2)
    ax.text(3.6, y, "without it (base word alone)", fontsize=17, va="center")
    ax.barh(y, 0.32, left=7.95, height=0.24, color=BLUE, hatch="//", edgecolor="white", alpha=0.6, lw=0)
    ax.text(8.39, y, f"fewer than {FEW_VERBS} verbs", fontsize=17, va="center")
    save(fig, out / "social_preview.png", 100)


def save(fig, path, dpi):
    fig.savefig(path, dpi=dpi, facecolor="white")
    plt.close(fig)
    height, width = plt.imread(path).shape[:2]
    print(f"wrote {path} ({width} x {height} px, {path.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__, formatter_class=RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", type=Path, default=REPO / "docs/figures", help="default %(default)s")
    out_dir = p.parse_args().out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    how_it_works(out_dir)
    social_preview(out_dir)
