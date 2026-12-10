"""
Make the results bundle for route A: the files reproduce_paper.ipynb needs that are too large for git, in one zip
that mirrors the repo layout, with a MANIFEST.json of their paths, sizes and SHA-256 hashes (handoff 7.4).

    python scripts/paper/make_results_bundle.py [--out outputs/final/bundle]

Contents (v1):
    outputs/false_friends/regular_endings/work/word_token_means.npy   41 MB: the probe's frame embeddings averaged
        per word token (334,008 x 32, float32; scripts/false_friends/regular_endings/01_token_means.py). Lets the
        notebook recompute the Word no-step baseline and three regular-ending false-friend tables on a CPU.
    outputs/false_friends/regular_endings/work/MANIFEST.json          the manifest (reproduce.py checks the hash)

To use it: unzip in the repo root (the files land in their repo paths, which .gitignore keeps out of git), then run
reproduce_paper.ipynb. Bart uploads the zip as a GitHub release asset at the end (a stop point: not done here).
"""

from argparse import ArgumentParser
from datetime import date
import hashlib
import json
from pathlib import Path
import zipfile

REPO = Path(__file__).resolve().parents[2]
NAME = "morph2vec_results_bundle_v1"
FILES = ["outputs/false_friends/regular_endings/work/word_token_means.npy"]
MANIFEST = "outputs/false_friends/regular_endings/work/MANIFEST.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main(args):
    missing = [f for f in FILES if not (REPO / f).exists()]
    if missing:
        raise SystemExit(f"missing: {missing} (rebuild with scripts/false_friends/regular_endings/01_token_means.py)")
    manifest = {"bundle": NAME, "created": date.today().isoformat(),
                "how_to_use": "unzip in the repository root, then run reproduce_paper.ipynb",
                "files": [{"path": f, "bytes": (REPO / f).stat().st_size, "sha256": sha256(REPO / f)} for f in FILES]}
    text = json.dumps(manifest, indent=2) + "\n"
    args.out.mkdir(parents=True, exist_ok=True)
    zpath = args.out / f"{NAME}.zip"
    with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for f in FILES:
            z.write(REPO / f, arcname=f)
        z.writestr(MANIFEST, text)
    (args.out / "MANIFEST.json").write_text(text, encoding="utf-8")
    print(text)
    print(f"wrote {zpath.relative_to(REPO).as_posix() if zpath.is_relative_to(REPO) else zpath} "
          f"({zpath.stat().st_size / 1e6:.1f} MB), SHA-256 {sha256(zpath)}")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=REPO / "outputs/final/bundle")
    main(p.parse_args())
