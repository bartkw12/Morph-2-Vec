"""
Analogies between vowel-change (ablaut) past tenses and phonologically parallel non-inflections:

    sing : sang :: pin : ?    (pan)

`sing -> sang` is a real past tense; `pin -> pan` is the same vowel change [ɪ] -> [æ] between two
unrelated words. This mirrors the paper's false-friend design (daughter : daughters :: beside : besides)
for a non-concatenative inflection. If analogy transfers as well to false friends as between real
ablaut pairs, the offset encodes the sound change rather than PAST.

Pronunciations are space-separated ARPAbet strings (as produced by `common.most_common_pron`).
"""

from collections import defaultdict
import itertools
import re
from typing import Optional

import numpy as np
import pandas as pd

from src.analysis.offsets import unit


VOWELS = {"AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW"}

# archaic pronouns and auxiliaries that are frequent in LibriSpeech but missing from spaCy's stop list
ARCHAIC_FUNCTION_WORDS = {"thee", "thou", "thy", "thine", "thyself", "ye", "hath", "doth", "hast", "dost", "shalt"}


def function_words() -> set[str]:
    """spaCy's English stop words plus `ARCHAIC_FUNCTION_WORDS`."""
    from spacy.lang.en.stop_words import STOP_WORDS
    return set(STOP_WORDS) | ARCHAIC_FUNCTION_WORDS


def is_inflected_form(word: str) -> bool:
    """True if lemminflect knows any reading of `word` as an inflection of another lemma
    (fell -> fall, grown -> grow, saw -> see)."""
    import lemminflect
    return any(lemma != word for lemmas in lemminflect.getAllLemmas(word).values() for lemma in lemmas)


def phones(pron: str) -> tuple[str, ...]:
    """ARPAbet phones with stress digits removed."""
    return tuple(re.sub(r"\d", "", p) for p in pron.split())


def vowel_alternation(pron_a: str, pron_b: str) -> Optional[tuple[int, str, str]]:
    """(position, vowel in a, vowel in b) if the two pronunciations differ in exactly one vowel, else None."""
    a, b = phones(pron_a), phones(pron_b)
    if len(a) != len(b):
        return None
    diff = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
    if len(diff) != 1 or a[diff[0]] not in VOWELS or b[diff[0]] not in VOWELS:
        return None
    i = diff[0]
    return i, a[i], b[i]


def ablaut_pairs(vbd: pd.DataFrame, pron: pd.Series) -> pd.DataFrame:
    """
    The pairs of `vbd` (columns base, inflected) whose pronunciations differ in a single vowel,
    e.g. sing/sang, find/found, come/came. Adds `alternation` ("IH>AE") and `position`.
    """
    rows = []
    for base, past in zip(vbd.base, vbd.inflected):
        if base not in pron.index or past not in pron.index:
            continue
        alt = vowel_alternation(pron[base], pron[past])
        if alt is not None:
            rows.append({"base": base, "inflected": past, "alternation": f"{alt[1]}>{alt[2]}", "position": alt[0]})
    return pd.DataFrame(rows, columns=["base", "inflected", "alternation", "position"])


def false_friend_pairs(pron: pd.Series, alternations: set[str],
                       exclude_words: set[str] = frozenset(),
                       exclude_pairs: set[frozenset] = frozenset()) -> pd.DataFrame:
    """
    Ordered pairs of distinct labels (a, b) whose pronunciations differ only by one of `alternations`,
    e.g. pin/pan for "IH>AE". Words in `exclude_words` and pairs in `exclude_pairs` (unordered) are
    skipped; use these to drop real inflections (e.g. any word that is itself an inflected form).
    """
    # (phones with one vowel slot blanked) -> [(label, vowel, position)]
    slots = defaultdict(list)
    for label, p in pron.items():
        if label in exclude_words:
            continue
        ph = phones(p)
        for i, x in enumerate(ph):
            if x in VOWELS:
                slots[ph[:i] + ("_",) + ph[i + 1:]].append((label, x, i))

    rows = []
    for entries in slots.values():
        for (a, va, i), (b, vb, _) in itertools.permutations(entries, 2):
            alt = f"{va}>{vb}"
            if va != vb and alt in alternations and frozenset((a, b)) not in exclude_pairs:
                rows.append({"base": a, "inflected": b, "alternation": alt, "position": i})
    return pd.DataFrame(rows, columns=["base", "inflected", "alternation", "position"])


# --------------------------------------------------------------------------- trials

def _sample_combos(src: pd.DataFrame, tgt: pd.DataFrame, same: Optional[bool], n: int,
                   rng: np.random.Generator, max_rounds=20) -> list[tuple[int, int]]:
    """Up to `n` distinct (source row, target row) combinations that share no word and, if `same`
    is not None, do (True) or do not (False) share an alternation."""
    if len(src) == 0 or len(tgt) == 0:
        return []
    alt_s = src["alternation"].to_numpy() if "alternation" in src else np.full(len(src), None)
    alt_t = tgt["alternation"].to_numpy() if "alternation" in tgt else np.full(len(tgt), None)
    words_s = list(zip(src.base, src.inflected))
    words_t = list(zip(tgt.base, tgt.inflected))

    def ok(i, j):
        if set(words_s[i]) & set(words_t[j]):
            return False
        return same is None or (alt_s[i] == alt_t[j]) == same

    if same:
        # matches are rare under random sampling, so enumerate them per alternation
        by_alt = tgt.groupby("alternation").indices
        candidates = [(i, j) for i, a in enumerate(alt_s) for j in by_alt.get(a, []) if ok(i, j)]
        if len(candidates) > n:
            candidates = [candidates[k] for k in rng.choice(len(candidates), n, replace=False)]
        return candidates

    out = set()
    for _ in range(max_rounds):
        i, j = rng.integers(len(src), size=4 * n), rng.integers(len(tgt), size=4 * n)
        out |= {(a, b) for a, b in zip(i, j) if ok(a, b)}
        if len(out) >= n:
            break
    out = sorted(out)
    if len(out) > n:
        out = [out[k] for k in rng.choice(len(out), n, replace=False)]
    return out


def make_trials(groups: dict[str, pd.DataFrame], conditions: list[tuple[str, str]],
                n: int = 1000, seed: int = 0) -> pd.DataFrame:
    """
    Analogy trials a : b :: c : d for each (source group, target group) in `conditions`.
    Groups are DataFrames with columns base, inflected and (optionally) alternation. When both groups
    have alternations, trials are split into same- and different-alternation subsets.
    """
    rng = np.random.default_rng(seed)
    trials = []
    for src_name, tgt_name in conditions:
        src, tgt = groups[src_name], groups[tgt_name]
        has_alt = "alternation" in src and "alternation" in tgt \
            and src.alternation.notna().all() and tgt.alternation.notna().all()
        for same in ([True, False] if has_alt else [None]):
            for i, j in _sample_combos(src, tgt, same, n, rng):
                s, t = src.iloc[i], tgt.iloc[j]
                trials.append({
                    "source": src_name, "target": tgt_name, "same_alternation": same,
                    "a": s.base, "b": s.inflected, "c": t.base, "d": t.inflected,
                    "source_alternation": s.get("alternation"), "target_alternation": t.get("alternation"),
                })
    return pd.DataFrame(trials)


def analogy_ranks(type_vecs: pd.DataFrame, trials: pd.DataFrame,
                  pron: Optional[pd.Series] = None) -> pd.Series:
    """
    Rank of d among all labels by cosine to b - a + c (3CosAdd on unit-normalized type vectors).
    0 means d is the nearest neighbour. a, b and c are not candidates. If `pron` is given, a label
    pronounced the same as d (e.g. "sun" for "son") counts as a hit, as in the analogy pipeline.
    """
    labels = type_vecs.index
    pos = pd.Series(np.arange(len(labels)), index=labels)
    X = unit(type_vecs.to_numpy())
    A, B, Cc = (X[pos[trials[k]].to_numpy()] for k in "abc")
    S = unit(B - A + Cc) @ X.T

    homophones = None
    if pron is not None:
        p = pron.reindex(labels)
        homophones = p.groupby(p).indices  # pron -> positions

    ranks = np.empty(len(trials), dtype=int)
    for k, (a, b, c, d) in enumerate(trials[["a", "b", "c", "d"]].itertuples(index=False)):
        s = S[k]
        s[pos[[a, b, c]].to_numpy()] = -np.inf
        hits = [pos[d]]
        if homophones is not None and isinstance(pron.get(d), str):
            hits = list(set(hits) | set(homophones[pron[d]]) - set(pos[[a, b, c]]))
        target = s[hits].max()
        s[hits] = -np.inf
        ranks[k] = (s > target).sum()
    return pd.Series(ranks, index=trials.index, name="rank")
