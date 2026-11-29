from __future__ import annotations

import pytest

import evaluate


def test_wikibio_scores_the_released_samples_against_main_passage_labels(fake_embed) -> None:
    rows = [
        {
            "wiki_bio_test_idx": 17,
            "gpt3_text": "Main generation",
            "gpt3_sentences": ["Main generation"],
            "gpt3_text_samples": ["one cat", "one cat"],
            "annotation": ["accurate"],
        },
        {
            "wiki_bio_test_idx": 42,
            "gpt3_text": "Another main generation",
            "gpt3_sentences": ["Another main generation", "Additional sentence"],
            "gpt3_text_samples": ["birds migrate", "stones crumble"],
            "annotation": ["accurate", "minor_inaccurate"],
        },
        {
            "wiki_bio_test_idx": 51,
            "gpt3_text": "Final main generation",
            "gpt3_sentences": ["Final main generation"],
            "gpt3_text_samples": ["fish swim", "clouds drift"],
            "annotation": ["major_inaccurate"],
        },
    ]
    items = evaluate.wikibio_items(rows)
    assert [item["label"] for item in items] == ["grounded", "hallucinated", "hallucinated"]
    assert items[0]["samples"] == rows[0]["gpt3_text_samples"]
    result = evaluate.rank_items(items)
    assert result["auc_consistency"] == pytest.approx(1.0)
    assert result["auc_entropy"] == pytest.approx(1.0)
    assert result["auc_constant"] == pytest.approx(0.5)


def test_wikibio_rejects_unknown_annotations() -> None:
    rows = [{
        "wiki_bio_test_idx": 17,
        "gpt3_sentences": ["Main generation"],
        "gpt3_text_samples": ["one", "two"],
        "annotation": ["unknown"],
    }]
    with pytest.raises(ValueError, match="17.*annotation"):
        evaluate.wikibio_items(rows)
