"""Export one 32-d word-probe embedding per spoken word token, for sharing.

Produces the same token vectors the analogy experiments use (notebooks/analogy/run.ipynb
cells 7-9): the probe's frame outputs, mean-pooled over each word token's frames, for the
334,008 tokens (<= 100 per word type) of train-clean-100, layer 8.

Run from the repo root in the morph2vec env:
    python scripts/export_word_embeddings.py
Output: outputs/share/word_probe_token_embeddings.npz (about 44 MB) and a README next to it; about 3 min.
Memory: reads the hidden states' flat_idxs table (about 0.6 GB) and memory-maps the 2.2 GB frame embeddings.

Load it (needs only numpy):
    d = np.load("word_probe_token_embeddings.npz")
    X, words = d["embeddings"], d["word"]          # (334008, 32) float32, (334008,) str
    walked = X[words == "walked"]                  # every spoken token of "walked"
    d["utterance_id"][i], d["start_s"][i], d["end_s"][i]   # where token i is in the audio:
    # LibriSpeech id "103-1240-0000" = train-clean-100/103/1240/103-1240-0000.flac
"""
from pathlib import Path
import sys

import datasets
import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the repo root, for `src`
from src.analysis.state_space import StateSpaceAnalysisSpec, prepare_state_trajectory, flatten_trajectory

SPLIT = "librispeech-train-clean-100"
EMBEDDINGS = Path(f"outputs/model_embeddings/{SPLIT}/w2v2_8/ffff_32/word_broad_10frames_fixedlen25/{SPLIT}.npy")
SPEC = Path(f"outputs/analogy/inputs/{SPLIT}/w2v2/state_space_spec.h5")  # the subsampled spec (334,008 tokens)
HIDDEN_STATES = Path(f"outputs/hidden_states/w2v2_8/{SPLIT}.h5")  # only its small flat_idxs table is read
PREPROCESSED = Path(f"outputs/preprocessed_data/{SPLIT}")
OUT_DIR = Path("outputs/share")
SECONDS_PER_FRAME = 320 / 16000  # wav2vec2 frame stride: 320 samples at 16 kHz


def main():
    frames = np.load(EMBEDDINGS, mmap_mode="r")
    spec = StateSpaceAnalysisSpec.from_hdf5(str(SPEC))
    assert spec.is_compatible_with(frames)

    trajectory = prepare_state_trajectory(frames, spec, agg_fn_spec="mean", agg_fn_dimension=1)
    agg, agg_src = flatten_trajectory(trajectory)
    words = np.array(spec.labels, dtype=object)[agg_src[:, 0]].astype(str)
    print(f"{agg.shape[0]:,} tokens, {len(set(words)):,} word types, dim {agg.shape[1]}")

    # Map each token back to its recording: global frame span -> (utterance, frame within utterance)
    spans = np.array([spec.target_frame_spans[l][i] for l, i, _ in agg_src])  # inclusive (start, end)
    with h5py.File(HIDDEN_STATES, "r") as f:
        flat_idxs = f["flat_idxs"][:]
    utt_idx = flat_idxs[spans[:, 0], 0]
    assert (flat_idxs[spans[:, 1], 0] == utt_idx).all()
    utt_ids = np.array(datasets.load_from_disk(str(PREPROCESSED)).select_columns(["id"])["id"])
    start_s = flat_idxs[spans[:, 0], 1] * SECONDS_PER_FRAME
    end_s = (flat_idxs[spans[:, 1], 1] + 1) * SECONDS_PER_FRAME

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT_DIR / "word_probe_token_embeddings.npz",
                        embeddings=agg.astype(np.float32),
                        word=words,
                        instance_idx=agg_src[:, 1].astype(np.int32),
                        utterance_id=utt_ids[utt_idx],
                        start_s=start_s.astype(np.float32),
                        end_s=end_s.astype(np.float32))
    (OUT_DIR / "README.txt").write_text(
        "word_probe_token_embeddings.npz\n"
        "  embeddings   (N, 32) float32  word-probe output, mean over each spoken token's frames\n"
        "  word         (N,)    str      the token's word (alignment label, lower case)\n"
        "  instance_idx (N,)    int      which spoken instance of that word (0..99)\n"
        "  utterance_id (N,)    str      LibriSpeech id, e.g. 103-1240-0000 = train-clean-100/103/1240/103-1240-0000.flac\n"
        "  start_s, end_s (N,)  float32  the token's time in that recording, in seconds (20 ms frame resolution)\n"
        "Source: wav2vec2-base layer 8, linear probe ffff_32 (checkpoint-3200), LibriSpeech train-clean-100,\n"
        "<= 100 tokens per word type (the analogy universe of Gauthier et al. 2025). Compare with cosine.\n")
    print("wrote", OUT_DIR.resolve())


if __name__ == "__main__":
    main()
