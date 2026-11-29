from __future__ import annotations

import math

import pytest

from detectors import consistency_score, hallucination_score, semantic_entropy
from evaluate import load_items


def test_identical_answers_are_fully_consistent(fake_embed) -> None:
    same = ["Paris is the capital."] * 4
    assert consistency_score(same) == pytest.approx(1.0)
    assert semantic_entropy(same) == pytest.approx(0.0)
    assert hallucination_score(same) == pytest.approx(0.0, abs=1e-6)


def test_unrelated_answers_spread_over_clusters(fake_embed) -> None:
    spread = ["about twelve hundred people", "nearly three thousand residents",
              "under fifty families", "roughly nine hundred souls"]
    assert consistency_score(spread) < 0.5
    # Four answers in four clusters: the maximum entropy, log(4).
    assert semantic_entropy(spread) == pytest.approx(math.log(4))


def test_a_single_sample_carries_no_signal(fake_embed) -> None:
    assert consistency_score(["only one"]) == 1.0
    assert semantic_entropy(["only one"]) == 0.0


def test_entropy_counts_cluster_sizes(fake_embed) -> None:
    # Two identical pairs: two equal clusters, entropy log(2).
    pairs = ["it was 1932", "it was 1932", "built in 1840s", "built in 1840s"]
    assert semantic_entropy(pairs) == pytest.approx(math.log(2))


def test_the_dataset_is_well_formed() -> None:
    items = load_items()
    assert len(items) == 24
    assert sum(it["label"] == "hallucinated" for it in items) == 12
    assert {it["label"] for it in items} == {"grounded", "hallucinated"}
    assert all(len(it["samples"]) >= 2 for it in items)
    assert len({it["question"] for it in items}) == len(items)
