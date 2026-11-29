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
from a real model. Use --wikibio to benchmark on sampled GPT-3 passages with
human annotations on each main generation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from detectors import sample_scores

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "samples.json"
FIGURE = HERE / "figures" / "scores.png"


def load_items(path: Path = DATA) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))["items"]


def wikibio_items(rows: list[dict]) -> list[dict]:
    """Map the official SelfCheckGPT v3 JSON to passage-level evaluation items."""
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected a non-empty list of SelfCheckGPT passages")
    items = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Expected a JSON object for each SelfCheckGPT passage")
        passage_id = row.get("wiki_bio_test_idx", "unknown")
        samples = row.get("gpt3_text_samples")
        if (not isinstance(samples, list) or len(samples) < 2
                or any(not isinstance(sample, str) or not sample.strip() for sample in samples)):
            raise ValueError(f"Passage {passage_id}: expected at least two non-empty samples")
        annotations = row.get("annotation")
        sentences = row.get("gpt3_sentences")
        valid = ("accurate", "minor_inaccurate", "major_inaccurate")
        if (not isinstance(annotations, list) or not annotations
                or not isinstance(sentences, list) or len(annotations) != len(sentences)
                or any(annotation not in valid for annotation in annotations)):
            raise ValueError(f"Passage {passage_id}: invalid sentence annotation")
        items.append({
            "label": "hallucinated" if any(label != "accurate" for label in annotations)
            else "grounded",
            "samples": samples,
        })
    if len({item["label"] for item in items}) < 2:
        raise ValueError("ROC AUC needs both fully accurate and inaccurate passages")
    return items


def rank_items(items: list[dict]) -> dict:
    """Score repeated samples and report rank metrics without fitting a threshold."""
    y = np.array([1 if it["label"] == "hallucinated" else 0 for it in items])
    consistency, entropy = np.array([sample_scores(it["samples"]) for it in items]).T
    hall_score = 1.0 - consistency  # higher = more likely hallucinated

    return {
        "items": items,
        "y": y,
        "hall_score": hall_score,
        "entropy": entropy,
        "auc_consistency": float(roc_auc_score(y, hall_score)),
        "auc_entropy": float(roc_auc_score(y, entropy)),
        "auc_constant": float(roc_auc_score(y, np.zeros(len(y)))),
    }


def run(items: list[dict] | None = None) -> dict:
    """Score the toy items and fit an illustrative threshold on the same data."""
    result = rank_items(load_items() if items is None else items)
    y, hall_score = result["y"], result["hall_score"]
    threshold = (hall_score[y == 1].mean() + hall_score[y == 0].mean()) / 2
    result["threshold"] = float(threshold)
    result["accuracy"] = float(((hall_score >= threshold) == y).mean())
    return result


def save_figure(r: dict, path: Path = FIGURE) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    y, hall_score, entropy = r["y"], r["hall_score"], r["entropy"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    bins = np.linspace(0, hall_score.max() + 0.05, 12)
    ax1.hist(hall_score[y == 0], bins=bins, alpha=0.7, label="grounded")
    ax1.hist(hall_score[y == 1], bins=bins, alpha=0.7, label="hallucinated")
    ax1.axvline(r["threshold"], color="k", linestyle="--", linewidth=1, label="threshold")
    ax1.set_title(f"Hallucination score (1 - consistency)\nAUC = {r['auc_consistency']:.2f}")
    ax1.set_xlabel("score (higher = more likely made up)")
    ax1.set_ylabel("items")
    ax1.legend()

    ebins = np.linspace(0, entropy.max() + 0.1, 12)
    ax2.hist(entropy[y == 0], bins=ebins, alpha=0.7, label="grounded")
    ax2.hist(entropy[y == 1], bins=ebins, alpha=0.7, label="hallucinated")
    ax2.set_title(f"Semantic entropy\nAUC = {r['auc_entropy']:.2f}")
    ax2.set_xlabel("entropy over meaning clusters")
    ax2.legend()

    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the hallucination detectors.")
    parser.add_argument("--wikibio", type=Path, metavar="DATASET_JSON",
                        help="rank passages in the released SelfCheckGPT v3 JSON")
    args = parser.parse_args()
    if args.wikibio is not None:
        try:
            items = wikibio_items(json.loads(args.wikibio.read_text(encoding="utf-8")))
        except (OSError, ValueError) as error:
            parser.error(f"could not read {args.wikibio}: {error}")
        inaccurate = sum(item["label"] == "hallucinated" for item in items)
        print(f"SelfCheckGPT WikiBio: {len(items)} passages, {inaccurate} with inaccuracies, "
              f"{len(items) - inaccurate} fully accurate.", flush=True)
        result = rank_items(items)
        print(f"(1 - consistency) ROC AUC: {result['auc_consistency']:.3f}")
        print(f"semantic entropy  ROC AUC: {result['auc_entropy']:.3f}")
        print(f"constant score    ROC AUC: {result['auc_constant']:.3f}")
        return

    items = load_items()
    n_hall = sum(it["label"] == "hallucinated" for it in items)
    print(f"{len(items)} items: {n_hall} hallucinated, {len(items) - n_hall} grounded\n")

    print("Scoring (first run downloads the ~90 MB embedding model)...")
    r = run(items)

    print("\n================  RESULTS  ================")
    print(f"  (1 - consistency)  AUC : {r['auc_consistency']:.3f}")
    print(f"  semantic entropy   AUC : {r['auc_entropy']:.3f}")
    print(f"  accuracy @ midpoint thr ({r['threshold']:.2f}): {r['accuracy']:.0%}")
    print("==========================================\n")

    # Show the items the consistency signal was least sure about.
    order = np.argsort(np.abs(r["hall_score"] - r["threshold"]))
    print("Closest calls (where the signal is weakest):")
    for i in order[:3]:
        print(f'  [{items[i]["label"]:>11}] score {r["hall_score"][i]:.2f}  '
              f'"{items[i]["question"][:55]}"')
    print()

    path = save_figure(r)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
