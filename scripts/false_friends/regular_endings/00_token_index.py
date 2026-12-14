"""
Step 0 of the regular-ending false friends: the token index of the Word space, from the analogy spec.

    labels.json      the 32,046 word labels, in spec order (spec.labels)
    token_label.npy  (334,008,) int32: each token's label index, in the order run.ipynb builds its token vectors
                     (label by label, instance by instance: flatten_trajectory after mean pooling)
    spans.npy        (334,008, 2) int64: each token's first and last frame (inclusive) in the frame embeddings

These were exported on Bart's PC for the cloud session (ff_work/). --check <folder> compares the new files with
those copies.

    python scripts/false_friends/regular_endings/00_token_index.py [--check <folder with the ff_work copies>]
"""

import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ff_common as F  # noqa: E402

sys.path.insert(0, str(F.C.REPO_ROOT))
from src.analysis.state_space import StateSpaceAnalysisSpec  # noqa: E402


def main(args):
    spec = StateSpaceAnalysisSpec.from_hdf5(str(F.C.INPUTS / "state_space_spec.h5"))  # the subsampled spec
    labels = list(spec.labels)
    token_label = np.concatenate([np.full(len(fs), i, dtype=np.int32) for i, fs in enumerate(spec.target_frame_spans)])
    spans = np.concatenate([np.asarray(fs, dtype=np.int64).reshape(-1, 2) for fs in spec.target_frame_spans])
    assert len(token_label) == len(spans) == 334008, (len(token_label), len(spans))
    assert (spans[:, 1] >= spans[:, 0]).all()

    args.work_dir.mkdir(parents=True, exist_ok=True)
    (args.work_dir / "labels.json").write_text(json.dumps(labels), encoding="utf-8")
    np.save(args.work_dir / "token_label.npy", token_label)
    np.save(args.work_dir / "spans.npy", spans)
    print(f"wrote {args.work_dir}: {len(labels):,} labels, {len(token_label):,} tokens")

    if args.check:
        ref_labels = json.loads((args.check / "labels.json").read_text(encoding="utf-8"))
        ok = {"labels.json": ref_labels == labels}
        for name, new in [("token_label.npy", token_label), ("spans.npy", spans)]:
            ref = np.load(args.check / name)
            ok[name] = ref.dtype == new.dtype and np.array_equal(ref, new)
        print("check against", args.check, ok)
        if not all(ok.values()):
            raise SystemExit("token index differs from the reference copies")


if __name__ == "__main__":
    p = F.parser(__doc__, token_means=False)
    p.add_argument("--check", type=Path, default=None, help="folder with labels.json, token_label.npy, spans.npy")
    main(p.parse_args())
