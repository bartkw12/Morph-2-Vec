"""
Step 1 of the regular-ending false friends: mean-pool the probe's (Word) frame embeddings into one vector per word
token (334,008 tokens), exactly as run.ipynb does (mean over frames start..end inclusive). Writes
word_token_means.npy to the work folder. Reads the 2.2 GB frame embeddings in blocks with seek + fromfile (memory
mapping crashed on a mounted drive); peak memory is about 1 GB.

Ported from the package's false_friends/scripts/token_means.py (the version that produced the cloud session's
word_token_means.npy). --check <file> compares the result with an existing copy.

    python scripts/false_friends/regular_endings/01_token_means.py [--check outputs/past_tense_ff/work/word_token_means.npy]
"""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ff_common as F  # noqa: E402


def main(args):
    emb_path, spans_path = args.embeddings, args.work_dir / "spans.npy"
    out_path = args.work_dir / "word_token_means.npy"
    with open(emb_path, "rb") as f:
        version = np.lib.format.read_magic(f)
        # public header readers (the package's private _read_array_header is gone in newer numpy)
        read_header = (np.lib.format.read_array_header_1_0 if version == (1, 0)
                       else np.lib.format.read_array_header_2_0)
        shape, fortran, dtype = read_header(f)
        offset = f.tell()
    assert not fortran and dtype == np.float32
    D = shape[1]
    sp = np.load(spans_path)
    order = np.argsort(sp[:, 0], kind="stable")
    out = np.zeros((len(sp), D), dtype=np.float32)
    CH = 20000
    with open(emb_path, "rb") as f:
        for k in range(0, len(order), CH):
            idx = order[k:k + CH]
            lo, hi = int(sp[idx, 0].min()), int(sp[idx, 1].max()) + 1
            f.seek(offset + lo * D * 4)
            block = np.fromfile(f, dtype=np.float32, count=(hi - lo) * D)
            assert block.size == (hi - lo) * D, (k, block.size)
            block = block.reshape(hi - lo, D).astype(np.float64)
            cs = np.vstack([np.zeros((1, D)), np.cumsum(block, axis=0)])
            s, e = sp[idx, 0] - lo, sp[idx, 1] - lo + 1
            out[idx] = ((cs[e] - cs[s]) / (e - s)[:, None]).astype(np.float32)
            print(k, hi - lo, flush=True)
    np.save(out_path, out)
    print("done", out.shape, np.isfinite(out).all(), "->", out_path)
    if args.check:
        ref = np.load(args.check)
        same = ref.dtype == out.dtype and np.array_equal(ref, out)
        print("check against", args.check, "identical" if same else f"DIFFERENT (max |diff| {np.abs(ref - out).max():g})")
        if not same:
            raise SystemExit(1)


if __name__ == "__main__":
    p = F.parser(__doc__, token_means=False)
    p.add_argument("--embeddings", type=Path, default=F.C.EMBEDDINGS,
                   help="the probe's frame embeddings (default: the paper's probe, %(default)s)")
    p.add_argument("--check", type=Path, default=None, help="an existing word_token_means.npy to compare with")
    main(p.parse_args())
