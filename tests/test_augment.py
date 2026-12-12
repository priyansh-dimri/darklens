"""Unit tests for seeded OCR-noise augmenter."""
from __future__ import annotations

import random

from darklens.augment import EDIT_FUNCTIONS, augment_text, augment_texts


def test_augment_determinism_and_rate() -> None:
    samples = ["Only 2 left in stock! Hurry up, offer ends soon."] * 200
    a = augment_texts(samples, seed=42, p=0.3)
    b = augment_texts(samples, seed=42, p=0.3)
    c = augment_texts(samples, seed=99, p=0.3)
    assert a == b
    assert a != c
    changed = sum(1 for orig, aug in zip(samples, a) if orig != aug)
    assert 35 <= changed <= 85, f"Unexpected augmentation count: {changed}/200"


def test_augment_respects_mask() -> None:
    samples = ["Only 2 left!", "Buy now!"] * 20
    mask = [i % 2 == 0 for i in range(len(samples))]
    out = augment_texts(samples, seed=0, p=1.0, mask=mask)
    for i, m in enumerate(mask):
        if not m:
            assert out[i] == samples[i]


def test_all_nine_edits_change_applicable_text() -> None:
    rng = random.Random(7)
    inputs = {
        "o_0_swap": "Only 0 left",
        "l_1_I_swap": "Only 1 Item",
        "rn_m_swap": "Confirm order now",
        "s_5_swap": "Last 5 items",
        "drop_punct": "Hurry, buy now!",
        "flip_word_case": "Limited time offer",
        "split_line": "Limited time offer",
        "insert_stray_char": "Limited time",
        "replace_number": "Only 42 left in stock",
    }
    assert set(EDIT_FUNCTIONS.keys()) == set(inputs.keys())
    for name, fn in EDIT_FUNCTIONS.items():
        res = fn(inputs[name], rng)
        assert res != inputs[name], f"Edit {name} did not change {inputs[name]!r}"
        assert isinstance(augment_text(inputs[name], rng, p=1.0), str)
