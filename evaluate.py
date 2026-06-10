"""
Run the consistency / semantic-entropy detectors over the toy dataset and see
how well they separate the grounded items from the hallucinated ones.

What this reports:
  - AUC for each signal (how well it ranks hallucinated above grounded),
  - accuracy at a simple midpoint threshold,
  - a couple of example items,
  - a figure (figures/scores.png) with the score distributions per class.

Honest reading of the result: the dataset is hand-written so that grounded items
have agreeing answers and hallucinated items have disagreeing ones. So a high AUC
here mostly confirms the metric measures what I intended and cleanly separates
consistent from divergent answer sets -- not that it would catch hallucinations
from a real model. For that you'd run it on actual sampled outputs (e.g. on
TruthfulQA-style prompts) with human labels. This is the scaffolding for that.
"""

from __future__ import annotations

import json

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score

from detectors import consistency_score, semantic_entropy


def main() -> None:
    with open("data/samples.json", "r", encoding="utf-8") as f:
        data = json.load(f)
    items = data["items"]

    y = np.array([1 if it["label"] == "hallucinated" else 0 for it in items])
    print(f"{len(items)} items: {int(y.sum())} hallucinated, {int((1 - y).sum())} grounded\n")

    print("Scoring (first run downloads the ~90 MB embedding model)...")
    consistency = np.array([consistency_score(it["samples"]) for it in items])
    entropy = np.array([semantic_entropy(it["samples"]) for it in items])
    hall_score = 1.0 - consistency      # higher = more likely hallucinated

    auc_consistency = roc_auc_score(y, hall_score)
    auc_entropy = roc_auc_score(y, entropy)

    # A simple, interpretable threshold: midpoint between the class means.
    thr = (hall_score[y == 1].mean() + hall_score[y == 0].mean()) / 2
    pred = (hall_score >= thr).astype(int)
    acc = (pred == y).mean()

    print("\n================  RESULTS  ================")
    print(f"  (1 - consistency)  AUC : {auc_consistency:.3f}")
    print(f"  semantic entropy   AUC : {auc_entropy:.3f}")
    print(f"  accuracy @ midpoint thr ({thr:.2f}): {acc:.0%}")
    print("==========================================\n")

    # Show the items the consistency signal was least sure about.
    order = np.argsort(np.abs(hall_score - thr))
    print("Closest calls (where the signal is weakest):")
    for i in order[:3]:
        print(f'  [{items[i]["label"]:>11}] score {hall_score[i]:.2f}  '
              f'"{items[i]["question"][:55]}"')
    print()

    # ---- Figure: score distribution per class --------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    bins = np.linspace(0, hall_score.max() + 0.05, 12)
    ax1.hist(hall_score[y == 0], bins=bins, alpha=0.7, label="grounded")
    ax1.hist(hall_score[y == 1], bins=bins, alpha=0.7, label="hallucinated")
    ax1.axvline(thr, color="k", linestyle="--", linewidth=1, label="threshold")
    ax1.set_title(f"Hallucination score (1 - consistency)\nAUC = {auc_consistency:.2f}")
    ax1.set_xlabel("score (higher = more likely made up)")
    ax1.set_ylabel("items")
    ax1.legend()

    ebins = np.linspace(0, entropy.max() + 0.1, 12)
    ax2.hist(entropy[y == 0], bins=ebins, alpha=0.7, label="grounded")
    ax2.hist(entropy[y == 1], bins=ebins, alpha=0.7, label="hallucinated")
    ax2.set_title(f"Semantic entropy\nAUC = {auc_entropy:.2f}")
    ax2.set_xlabel("entropy over meaning clusters")
    ax2.legend()

    fig.tight_layout()
    fig.savefig("figures/scores.png", dpi=130, bbox_inches="tight")
    print("Saved figures/scores.png")


if __name__ == "__main__":
    main()
