"""
Shared paths, constants and helpers for the midpoint past-tense scripts (`scripts/past_tense/*.py`).

Everything else comes from `scripts/feasibility/common.py` (imported here as `C`). Its `save_fig` /
`save_table` are NOT used: they write into outputs/feasibility/, which this work must not change.
Import from a script with

    sys.path.insert(0, str(Path(__file__).resolve().parent)); import pt_common as P; C = P.C
"""

from datetime import datetime
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "feasibility"))
import common as C  # noqa: E402

REPO_ROOT = C.REPO_ROOT
sys.path.insert(0, str(REPO_ROOT))

# --------------------------------------------------------------------------- paths

OUT = C.ROOT / "outputs/past_tense"
DATA, FIGURES, TABLES = (OUT / d for d in ("data", "figures", "tables"))
RUNS = OUT / "runs"
RUN_LOG = OUT / "run_log.md"
NOTEBOOK = "notebooks/past_tense/run_past_tense.ipynb"
RUN_DIRS = {"Word": "word", "Wav2Vec": "wav2vec"}

# Inputs of every past-tense script. They always come from the midpoint folders, also when a script's
# outputs are redirected with `configure` (seed probes, other pooling).
CLASSES_CSV = TABLES / "vbd_classes.csv"
MAIN_DATA = DATA
MAIN_TABLES = TABLES

# Final-paper runs log here (handoff section 1), not in the midpoint run log.
FINAL_OUT = C.REPO_ROOT / "outputs/final"
FINAL_RUN_LOG = FINAL_OUT / "run_log.md"


def configure(out_dir=None, run_log=None):
    """
    Redirect this script's outputs: `out_dir` gets data/, figures/ and tables/ (default
    outputs/past_tense, the midpoint run), and `run_log` gets the run-log row (default
    outputs/past_tense/run_log.md). Call it before any output is written. Inputs such as
    vbd_classes.csv are still read from the midpoint folders (CLASSES_CSV, MAIN_DATA, MAIN_TABLES).
    """
    global OUT, DATA, FIGURES, TABLES, RUN_LOG
    if out_dir is not None:
        OUT = Path(out_dir).resolve()
        DATA, FIGURES, TABLES = (OUT / d for d in ("data", "figures", "tables"))
    if run_log is not None:
        RUN_LOG = Path(run_log).resolve()


def parse_agg_fn(spec: str):
    """Token pooling from the command line: 'mean' -> "mean" (the paper); 'mean_last_frac:0.333' ->
    ("mean_last_frac", 0.333), a meta aggregator of src/analysis/state_space.py with one argument
    (integer arguments such as 'mean_last_k:3' stay int)."""
    if ":" not in spec:
        return spec
    name, arg = spec.split(":", 1)
    return name, int(arg) if arg.isdigit() else float(arg)


def add_output_args(parser):
    """`--out-dir` and `--run-log` for `configure`; both default to the midpoint run's locations."""
    parser.add_argument("--out-dir", default=None,
                        help="write data/, figures/ and tables/ here instead of outputs/past_tense")
    parser.add_argument("--run-log", default=None,
                        help="append the run-log row here instead of outputs/past_tense/run_log.md "
                             f"(final-paper runs: {FINAL_RUN_LOG.relative_to(C.REPO_ROOT).as_posix()})")

# --------------------------------------------------------------------------- verb classes

CAVEAT = "Verb classes are automatic (common.auto_class), not hand-checked."

# common.auto_class -> the class used in the midpoint run ("check" pairs are excluded)
AUTO_TO_PAST = {
    "regular_t": "regular", "regular_d": "regular", "regular_id": "regular",
    "semi_regular_candidate": "semi_regular", "devoicing": "devoicing",
    "irregular_unclassified": "vowel_change", "suppletive": "suppletive", "check": "exclude",
}
AUTO_ALLOMORPH = {"regular_t": "T", "regular_d": "D", "regular_id": "IH D"}
PAST_CLASSES = ["regular", "semi_regular", "devoicing", "vowel_change", "suppletive"]
IRREGULAR_CLASSES = PAST_CLASSES[1:]
# does the past end in an added t/d? (regulars do; the two-bin summary uses the irregular classes only)
ADDS_STOP = {"regular": True, "semi_regular": True, "devoicing": True, "vowel_change": False, "suppletive": False}
CLASS_LABELS = {
    "regular": "regular", "semi_regular": "semi-regular", "devoicing": "devoicing",
    "vowel_change": "vowel change", "suppletive": "suppletive",
}
CLASS_EXAMPLES = {
    "regular": "walked, played", "semi_regular": "kept, felt, told", "devoicing": "sent, built",
    "vowel_change": "sang, took, came", "suppletive": "went, was",
}
ALLOMORPH_LABELS = {"T": "[t]", "D": "[d]", "IH D": "[ɪd]"}


def edit_distance(a: list, b: list) -> int:
    """Levenshtein distance between two phone sequences."""
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def parse_experiment(name: str) -> dict:
    """`reg_T_to_semi_regular` -> source/target class (and source allomorph) of a midpoint experiment."""
    src, tgt = name.split("_to_")
    allomorph = None
    if m := re.fullmatch(r"reg_(T|D)", src):
        src, allomorph = "reg", m.group(1)
    fix = lambda c: "regular" if c == "reg" else c
    return {"source": fix(src), "source_allomorph": allomorph, "target": fix(tgt)}


# --------------------------------------------------------------------------- output

def save_fig(fig, name: str):
    """Save to outputs/past_tense/figures as png (dpi 200) and pdf."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png", dpi=200)
    fig.savefig(FIGURES / f"{name}.pdf")


def save_table(df: pd.DataFrame, name: str, index=False):
    TABLES.mkdir(parents=True, exist_ok=True)
    df.to_csv(TABLES / f"{name}.csv", index=index)


def log_run(command: str, start: datetime, end: datetime, outcome: str):
    """Append one row to the command table in run_log.md."""
    text = RUN_LOG.read_text(encoding="utf-8")
    n = len(re.findall(r"^\| \d+ \|", text, flags=re.M)) + 1
    row = f"| {n} | {start:%m-%d %H:%M:%S} | {end:%m-%d %H:%M:%S} | `{command}` | {outcome} |\n"
    RUN_LOG.write_text(text.rstrip("\n") + "\n" + row, encoding="utf-8")
