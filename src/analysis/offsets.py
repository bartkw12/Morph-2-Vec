"""
Inflection offset vectors, e.g. vec(walked) - vec(walk), and their geometry.

The paper's word probe (`conf/model/ffff_32.yaml`) has `num_layers: 0`, so it is a single
linear map applied frame by frame: e_t = W h_t + b, with W of shape (32, 768). A word token's
vector is the mean of its frame embeddings (as in `notebooks/analogy/run.ipynb`), so

    vec(walked) - vec(walk) = W (mean h[walked] - mean h[walk])

and the bias cancels. The same offsets can therefore be studied in probe space (32-d) or in
wav2vec2 hidden-state space (768-d), with W linking the two.
"""

from typing import Optional, Union

import h5py
import numpy as np
import pandas as pd

from src.analysis.state_space import StateSpaceAnalysisSpec


def load_probe(checkpoint_dir: str) -> tuple[np.ndarray, np.ndarray]:
    """Return the probe's weight W (output_dim, input_dim) and bias b (output_dim,)."""
    from pathlib import Path
    from src.models.integrator import ContrastiveEmbeddingModel

    # a missing local path would otherwise be read as a Hugging Face Hub repo id
    if not Path(checkpoint_dir).is_dir():
        raise FileNotFoundError(f"No probe checkpoint at {checkpoint_dir}")
    model = ContrastiveEmbeddingModel.from_pretrained(checkpoint_dir)
    if model.config.num_layers != 0:
        raise ValueError(f"Probe at {checkpoint_dir} has {model.config.num_layers} RNN layers; "
                         "it is not a single linear map")
    fc = model.rnn.fc
    return fc.weight.detach().cpu().numpy(), fc.bias.detach().cpu().numpy()


def token_vectors(frames: Union[np.ndarray, h5py.Dataset],
                  spec: StateSpaceAnalysisSpec,
                  labels: list[str],
                  layer: int = 0,
                  transform: Optional[tuple[np.ndarray, np.ndarray]] = None,
                  ) -> dict[str, np.ndarray]:
    """
    Mean frame representation of every token of each label in `labels`.

    `frames` is either the probe embeddings (num_frames, D) or the hidden states
    (num_frames, num_layers, D); for the latter `layer` picks the layer. If `transform`
    is a probe (W, b), each token mean is mapped through it.

    Returns {label: (num_tokens, D) array}.
    """
    label_to_idx = {label: i for i, label in enumerate(spec.labels)}
    ret = {}
    for label in labels:
        spans = spec.target_frame_spans[label_to_idx[label]]
        vecs = []
        for start, end in spans:
            x = frames[start:end + 1]
            if x.ndim == 3:
                x = x[:, layer]
            vecs.append(np.asarray(x, dtype=np.float64).mean(axis=0))
        vecs = np.stack(vecs)
        if transform is not None:
            W, b = transform
            vecs = vecs @ W.T + b
        ret[label] = vecs
    return ret


def type_vectors(token_vecs: dict[str, np.ndarray]) -> pd.DataFrame:
    """Average token vectors into one vector per label (rows indexed by label)."""
    return pd.DataFrame({label: vecs.mean(axis=0) for label, vecs in token_vecs.items()}).T


def pair_offsets(type_vecs: pd.DataFrame, pairs: pd.DataFrame,
                 base_col="base", inflected_col="inflected") -> np.ndarray:
    """Offsets vec(inflected) - vec(base), one row per row of `pairs`."""
    return type_vecs.loc[pairs[inflected_col]].to_numpy() - type_vecs.loc[pairs[base_col]].to_numpy()


def random_pair_offsets(type_vecs: pd.DataFrame, n: int, seed=0) -> np.ndarray:
    """Baseline: offsets between `n` random pairs of distinct labels."""
    rng = np.random.default_rng(seed)
    X = type_vecs.to_numpy()
    i = rng.integers(len(X), size=n)
    j = (i + rng.integers(1, len(X), size=n)) % len(X)
    return X[j] - X[i]


# --------------------------------------------------------------------------- geometry

def unit(X: np.ndarray, eps=1e-12) -> np.ndarray:
    return X / (np.linalg.norm(X, axis=-1, keepdims=True) + eps)


def pairwise_cosines(X: np.ndarray, Y: Optional[np.ndarray] = None) -> np.ndarray:
    """Cosine similarity of all pairs of rows (upper triangle only if Y is None)."""
    if Y is None:
        S = unit(X) @ unit(X).T
        return S[np.triu_indices(len(X), k=1)]
    return (unit(X) @ unit(Y).T).ravel()


def loo_mean_cosine(X: np.ndarray) -> np.ndarray:
    """Cosine of each offset with the mean of all *other* offsets (a consistency score)."""
    loo_means = (X.sum(axis=0, keepdims=True) - X) / (len(X) - 1)
    return (unit(X) * unit(loo_means)).sum(axis=1)


def explained_variance(X: np.ndarray, center=True) -> np.ndarray:
    """Fraction of variance per principal component. With center=False the shared
    (mean) direction counts as variance too, which is what we want for 'is there one direction'."""
    if center:
        X = X - X.mean(axis=0)
    s = np.linalg.svd(X, compute_uv=False)
    return s ** 2 / (s ** 2).sum()


def analogy_accuracy(type_vecs: pd.DataFrame, pairs: pd.DataFrame, offsets: np.ndarray,
                     exclude: Optional[dict[str, set[str]]] = None) -> pd.Series:
    """
    3CosAdd with a leave-one-out mean offset: for each pair, predict the label nearest
    (cosine) to vec(base) + mean(other offsets), excluding the base itself and any labels
    in `exclude[base]` (e.g. homophones). Returns the predicted label per pair.
    """
    X = type_vecs.to_numpy()
    Xn = unit(X)
    labels = type_vecs.index.to_numpy()
    loo_means = (offsets.sum(axis=0, keepdims=True) - offsets) / (len(offsets) - 1)
    queries = type_vecs.loc[pairs["base"]].to_numpy() + loo_means
    sims = unit(queries) @ Xn.T
    preds = []
    for k, base in enumerate(pairs["base"]):
        skip = {base} | (exclude.get(base, set()) if exclude else set())
        sims[k, np.isin(labels, list(skip))] = -np.inf
        preds.append(labels[sims[k].argmax()])
    return pd.Series(preds, index=pairs.index, name="predicted")
