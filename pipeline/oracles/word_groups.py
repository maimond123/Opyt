"""
pipeline/oracles/word_groups.py — texts grouped by their words. Each member is a list of texts (a
sampled person's posts for the people map, one saved item for the screen's topics); the groups
are what they have in common.

TF-IDF over each member's words, reduced through the member-by-member similarity, then grouped by
spherical k-means. Words gave crisper groups than vectors in measurement and need no embedding.
Nothing here names or judges a group: the host names each from its `words`.
"""
from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np

# At most this many groups, and about this many members per group below that.
MAX_GROUPS = 10
MEMBERS_PER_GROUP = 25
# A word must be used by at least this many members, and by at most this share of them: rarer is
# noise, commoner names no group.
MIN_USERS = 5
MAX_SHARE = 0.3
# The words kept, most widely used first. Bounds the members-by-words matrix (float32) on a large
# store: 1,142 members by 10,000 words is 46 MB.
MAX_WORDS = 10_000
# Dimensions kept from the member-by-member similarity, k-means rounds, and seeded runs.
DIMS = 200
ROUNDS = 50
RESTARTS = 10
# Shown per group.
WORDS_SHOWN = 8
CENTRAL_SHOWN = 5

_STRIP = re.compile(r"https?://\S+|\[[^\]]*\]\([^)]*\)|@\w+|&[a-z]+;")
# Two letters and up: "rl", "vc" and "ml" name subjects. The common two-letter words are stop words.
_WORD = re.compile(r"[a-z][a-z0-9\-]+")
_STOP = frozenset(
    "the a an and or of to in on for is it this that with as at by be are was i you we they my "
    "our your from not but have has just so if what all can will more about like do no one get "
    "how its it's im i'm don't me he she his her their them out up new now than then there here "
    "when who which would been were also into only very much any some these those amp rt "
    "us am go ok oh vs re ve ll id".split())


def tokens(texts: list[str]) -> list[str]:
    """One member's words: lowercased, links, mentions, HTML entities and stop words dropped."""
    return [w for t in texts for w in _WORD.findall(_STRIP.sub(" ", t).lower()) if w not in _STOP]


def group(members: list[list[str]],
          others: list[list[str]] = ()) -> tuple[list[dict], list[int | None]]:
    """Each member's texts → groups, largest first, each `{id, members, central, words}` with
    member and central indexes into `members`; and each of `others` placed onto the same groups
    (its group id, or None when it shares no word with any member) without moving them.
    Deterministic: the same texts give the same groups."""
    docs = [Counter(tokens(t)) for t in members]
    n = len(docs)
    used_by = Counter(w for d in docs for w in d)
    vocab = [w for w, c in used_by.most_common() if MIN_USERS <= c <= MAX_SHARE * n][:MAX_WORDS]
    idf = {w: math.log(n / used_by[w]) for w in vocab}
    index = {w: i for i, w in enumerate(vocab)}
    X = _weigh(docs, index, idf)

    # The member-by-member similarity is n×n, far smaller than members-by-words: its leading
    # eigenvectors give the same reduction an SVD of X would.
    values, vectors = np.linalg.eigh(X @ X.T)
    top = np.argsort(-values)[:min(DIMS, n - 1)]
    scale = np.sqrt(np.maximum(values[top], 1e-12))
    P = _unit(vectors[:, top] * scale)

    k = max(2, min(MAX_GROUPS, n // MEMBERS_PER_GROUP))
    labels, centres = _kmeans(P, k)

    # Another text projects onto the same words and dimensions: (x · Xᵀ) U / S.
    O = _weigh([Counter(tokens(t)) for t in others], index, idf)
    placed = []
    for row in O:
        if not row.any():
            placed.append(None)
            continue
        placed.append(int((_unit((row @ X.T) @ vectors[:, top] / scale) @ centres.T).argmax()))

    groups = []
    for j in np.argsort(-np.bincount(labels, minlength=k), kind="stable"):
        in_group = np.where(labels == j)[0]
        if not len(in_group):
            continue
        central = in_group[np.argsort(-(P[in_group] @ centres[j]), kind="stable")[:CENTRAL_SHOWN]]
        words = np.argsort(-X[in_group].mean(0), kind="stable")[:WORDS_SHOWN]
        groups.append({"id": int(j), "members": in_group.tolist(), "central": central.tolist(),
                       "words": [vocab[w] for w in words]})
    return groups, placed


def _weigh(docs: list[Counter], index: dict[str, int], idf: dict[str, float]) -> np.ndarray:
    """TF-IDF rows, length-normalised: (1 + log tf) · idf."""
    X = np.zeros((len(docs), len(index)), np.float32)
    for r, d in enumerate(docs):
        for w, c in d.items():
            if w in index:
                X[r, index[w]] = (1 + math.log(c)) * idf[w]
    return _unit(X)


def _unit(M: np.ndarray) -> np.ndarray:
    return M / (np.linalg.norm(M, axis=-1, keepdims=True) + 1e-9)


def _kmeans(P: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Spherical k-means, the tightest of `RESTARTS` seeded runs, so a repeated call gives the same
    groups. One run can settle with two centres in one subject and two subjects sharing a centre,
    and nothing moves it out."""
    runs = [_kmeans_once(P, k, np.random.default_rng(seed)) for seed in range(RESTARTS)]
    return max(runs, key=lambda run: float((P * run[1][run[0]]).sum()))


def _kmeans_once(P: np.ndarray, k: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """One run from k-means++ starts: each next start drawn away from the ones already picked."""
    picked = [P[rng.integers(len(P))]]
    for _ in range(1, k):
        far = np.maximum(1 - (P @ np.stack(picked).T).max(1), 0) ** 2
        picked.append(P[rng.choice(len(P), p=far / far.sum())])
    centres = np.stack(picked)
    labels = np.zeros(len(P), int)
    for _ in range(ROUNDS):
        labels = (P @ centres.T).argmax(1)
        centres = _unit(np.stack([P[labels == j].mean(0) if (labels == j).any() else centres[j]
                                  for j in range(k)]))
    return labels, centres
