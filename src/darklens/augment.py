"""Seeded OCR-noise text augmentation for DarkLens training data."""
from __future__ import annotations

import random
import re
from typing import Sequence

STRAY_CHARS = ["|", "~", ".", "'", "_", "`"]
PUNCT_CHARS = set(".,!?;:'\"-()")


def _edit_o_0_swap(text: str, rng: random.Random) -> str:
    indices = [i for i, c in enumerate(text) if c in ("o", "O", "0")]
    if not indices:
        return text
    i = rng.choice(indices)
    repl = "0" if text[i] in ("o", "O") else rng.choice(["o", "O"])
    return text[:i] + repl + text[i + 1 :]


def _edit_l_1_i_swap(text: str, rng: random.Random) -> str:
    indices = [i for i, c in enumerate(text) if c in ("l", "I", "1")]
    if not indices:
        return text
    i = rng.choice(indices)
    choices = [c for c in ("l", "I", "1") if c != text[i]]
    return text[:i] + rng.choice(choices) + text[i + 1 :]


def _edit_rn_m_swap(text: str, rng: random.Random) -> str:
    matches = [m.span() for m in re.finditer(r"rn|m", text)]
    if not matches:
        return text
    s, e = rng.choice(matches)
    repl = "m" if text[s:e] == "rn" else "rn"
    return text[:s] + repl + text[e:]


def _edit_s_5_swap(text: str, rng: random.Random) -> str:
    indices = [i for i, c in enumerate(text) if c in ("s", "S", "5")]
    if not indices:
        return text
    i = rng.choice(indices)
    repl = "5" if text[i] in ("s", "S") else rng.choice(["s", "S"])
    return text[:i] + repl + text[i + 1 :]


def _edit_drop_punct(text: str, rng: random.Random) -> str:
    indices = [i for i, c in enumerate(text) if c in PUNCT_CHARS]
    if not indices:
        return text
    i = rng.choice(indices)
    return text[:i] + text[i + 1 :]


def _edit_flip_word_case(text: str, rng: random.Random) -> str:
    matches = list(re.finditer(r"[A-Za-z]+", text))
    if not matches:
        return text
    m = rng.choice(matches)
    w = m.group(0)
    if w.isupper():
        nw = w.lower()
    elif w.islower():
        nw = rng.choice([w.upper(), w.capitalize()])
    else:
        nw = rng.choice([w.lower(), w.upper()])
    return text[: m.start()] + nw + text[m.end() :]


def _edit_split_line(text: str, rng: random.Random) -> str:
    spaces = [i for i, c in enumerate(text) if c == " "]
    if not spaces:
        return text
    i = rng.choice(spaces)
    return text[:i] + "\n" + text[i + 1 :]


def _edit_insert_stray_char(text: str, rng: random.Random) -> str:
    if not text:
        return text
    pos = rng.randint(0, len(text))
    ch = rng.choice(STRAY_CHARS)
    return text[:pos] + ch + text[pos:]


def _edit_replace_number(text: str, rng: random.Random) -> str:
    matches = list(re.finditer(r"\d+", text))
    if not matches:
        return text
    m = rng.choice(matches)
    old = m.group(0)
    n = len(old)
    if n == 1:
        digits = [str(d) for d in range(10) if str(d) != old]
        new = rng.choice(digits)
    else:
        lo = 10 ** (n - 1)
        hi = (10**n) - 1
        val = rng.randint(lo, hi)
        if str(val) == old:
            val = lo if val < hi else hi - 1
        new = str(val)
    return text[: m.start()] + new + text[m.end() :]


EDIT_FUNCTIONS = {
    "o_0_swap": _edit_o_0_swap,
    "l_1_I_swap": _edit_l_1_i_swap,
    "rn_m_swap": _edit_rn_m_swap,
    "s_5_swap": _edit_s_5_swap,
    "drop_punct": _edit_drop_punct,
    "flip_word_case": _edit_flip_word_case,
    "split_line": _edit_split_line,
    "insert_stray_char": _edit_insert_stray_char,
    "replace_number": _edit_replace_number,
}


def augment_text(text: str, rng: random.Random, p: float = 0.3) -> str:
    """Apply OCR-noise augmentation to one text string with probability p."""
    if not text or rng.random() >= p:
        return text
    n_edits = rng.randint(1, 2)
    out = text
    names = list(EDIT_FUNCTIONS.keys())
    rng.shuffle(names)
    applied = 0
    for name in names:
        candidate = EDIT_FUNCTIONS[name](out, rng)
        if candidate != out:
            out = candidate
            applied += 1
            if applied >= n_edits:
                break
    return out


def augment_texts(
    texts: Sequence[str],
    seed: int = 0,
    p: float = 0.3,
    mask: Sequence[bool] | None = None,
) -> list[str]:
    """Augment a sequence of texts deterministically using seed (only where mask is True)."""
    rng = random.Random(seed)
    out: list[str] = []
    for i, t in enumerate(texts):
        if mask is not None and not mask[i]:
            out.append(t)
        else:
            out.append(augment_text(str(t), rng, p=p))
    return out
