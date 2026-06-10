"""
Reference-free hallucination signals from repeated samples.

The idea behind these (it's the SelfCheckGPT / semantic-entropy line of work):
if you ask a model the same question several times and the answers disagree on
the specifics, the model probably doesn't actually know -- it's making things up.
If the answers all say the same thing, it's more likely grounded. Neither needs a
reference answer, which is the appealing part.

Two signals here, both built on sentence embeddings:

  consistency_score  - mean pairwise cosine similarity across the samples.
                       High = the samples agree. Low = they diverge.
  semantic_entropy   - greedily cluster the samples by meaning, then take the
                       Shannon entropy over cluster sizes. 0 = one cluster
                       (all agree); higher = spread across several meanings.

The hallucination score we evaluate is (1 - consistency_score): higher means
more likely to be made up.

Caveats I'd want a reader to keep in mind:
  - The proper semantic-entropy method clusters by *bidirectional NLI
    entailment*, not an embedding-similarity threshold. The threshold is a cheap
    stand-in; it's coarser and the cutoff is arbitrary.
  - Embedding similarity rewards surface paraphrase, so it can call two answers
    "the same" when they share wording but differ in a number, and vice versa.
  - This only catches the kind of hallucination that shows up as *inconsistency*.
    A model that is confidently and consistently wrong sails right through.
"""

from __future__ import annotations

import numpy as np
from sentence_transformers import SentenceTransformer

_model: SentenceTransformer | None = None


def _embedder() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer("all-MiniLM-L6-v2")
    return _model


def _embed(samples: list[str]) -> np.ndarray:
    return _embedder().encode(samples, convert_to_numpy=True,
                              normalize_embeddings=True)


def consistency_score(samples: list[str]) -> float:
    """Mean pairwise cosine similarity across samples (1.0 = identical meaning)."""
    if len(samples) < 2:
        return 1.0
    v = _embed(samples)
    sims = v @ v.T
    iu = np.triu_indices(len(samples), k=1)        # upper triangle, no diagonal
    return float(sims[iu].mean())


def semantic_entropy(samples: list[str], sim_threshold: float = 0.8) -> float:
    """Cluster samples greedily by similarity, return entropy over cluster sizes."""
    if len(samples) < 2:
        return 0.0
    v = _embed(samples)
    clusters: list[list[int]] = []
    for i in range(len(samples)):
        placed = False
        for c in clusters:
            if float(v[i] @ v[c[0]]) >= sim_threshold:   # compare to cluster seed
                c.append(i)
                placed = True
                break
        if not placed:
            clusters.append([i])
    sizes = np.array([len(c) for c in clusters], dtype=float)
    p = sizes / sizes.sum()
    return float(-(p * np.log(p)).sum())


def hallucination_score(samples: list[str]) -> float:
    """Convenience: higher = more likely hallucinated. Just (1 - consistency)."""
    return 1.0 - consistency_score(samples)
