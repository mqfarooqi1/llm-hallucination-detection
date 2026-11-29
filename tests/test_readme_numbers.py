"""The numbers the README reports, re-run with the real embedding model.

If one of these fails, the README no longer describes what the code does.
"""

from __future__ import annotations

import pytest

import evaluate

pytestmark = pytest.mark.model


@pytest.fixture(scope="module")
def r() -> dict:
    return evaluate.run()


def test_the_auc_of_each_signal(r: dict) -> None:
    assert round(r["auc_consistency"], 3) == 0.896
    assert round(r["auc_entropy"], 3) == 0.927


def test_accuracy_at_the_midpoint_threshold(r: dict) -> None:
    assert round(r["threshold"], 2) == 0.41
    assert round(r["accuracy"] * 24) == 22  # 22 of 24, the README's 92%


def test_the_closest_calls_are_two_made_up_numbers_and_a_hexagon(r: dict) -> None:
    import numpy as np

    order = np.argsort(np.abs(r["hall_score"] - r["threshold"]))[:3]
    questions = [r["items"][i]["question"] for i in order]
    assert any("population" in q for q in questions)
    assert any("hexagon" in q for q in questions)
