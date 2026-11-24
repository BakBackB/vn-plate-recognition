"""metrics.py — string metrics for OCR evaluation (§7.6, §8)."""
from __future__ import annotations

from typing import Sequence


def levenshtein(a: str, b: str) -> int:
    """Edit distance, O(|a|*|b|) time, O(|b|) memory."""
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(pred: str, truth: str) -> float:
    """Character error rate d(pred, truth) / |truth|.

    Empty truth: 0.0 if pred is also empty, else 1.0 (avoids division by zero).
    """
    if not truth:
        return 0.0 if not pred else 1.0
    return levenshtein(pred, truth) / len(truth)


def plate_accuracy(preds: Sequence[str], truths: Sequence[str]) -> float:
    """Fraction of exact matches."""
    if len(preds) != len(truths):
        raise ValueError("preds and truths must have the same length")
    if not truths:
        return 0.0
    return sum(p == t for p, t in zip(preds, truths)) / len(truths)