"""postprocess.py — Stage 4: turn the OCR rows into a validated Vietnamese plate.

Why this stage exists (D5, D6): the plate has a strict grammar
(province code + series + number) and the OCR confuses look-alikes (0/D, 8/B,
5/S ...). We split the text into head (province + series) and number FIRST (by
layout, then by the dash), repair each character by the KIND OF CHARACTER its
position must hold, and only then check the grammar and the province table.

    RawText + layout  ->  PlateResult(text, valid, province, series, number, conf, reason)

Never raises on bad OCR text: an unreadable or impossible plate comes back with
`valid=False` and a `reason`. Everything that depends on regulations (province
codes, series letters, number length) comes from `PostprocessConfig`.

Not done here (see PROJECT_CONTEXT §12): military/diplomatic grammars, province
names, voting across video frames.
Python 3.9 compatible.
"""
from __future__ import annotations

import math
import re
from typing import List, Optional, Sequence, Tuple

from .config import PostprocessConfig
from .schemas import LAYOUT_TWO_ROW, PlateResult, RawText

# Why a plate is invalid (first failing check, in this order).
REASON_EMPTY = "empty_text"
REASON_BAD_HEAD = "bad_head"                    # not [2 digits][series letter][letter/digit]
REASON_BAD_NUMBER = "bad_number"                # not 4-5 digits (config)
REASON_UNKNOWN_PROVINCE = "unknown_province"    # province code not in the table

# Look-alike repair tables (§7.4). They are tuning constants, to be refined from
# the Stage 3 confusion list, not regulations.
TO_DIGIT = {"O": "0", "Q": "0", "D": "0", "I": "1", "L": "1",
            "Z": "2", "S": "5", "G": "6", "B": "8"}
TO_LETTER = {"0": "D", "8": "B", "5": "S", "2": "Z", "6": "G", "4": "A"}

# A 5-digit number is printed with a dot after the 3rd digit: 123.45.
_DOTTED_LEN = 5
_DOT_AFTER = 3


# ---------------------------------------------------------------- characters
def to_digit(c: str) -> str:
    """Digit look-alike of a letter (O -> 0); anything else is unchanged."""
    return TO_DIGIT.get(c, c)


def to_letter(c: str) -> str:
    """Letter look-alike of a digit (0 -> D); anything else is unchanged."""
    return TO_LETTER.get(c, c)


def clean(s: str) -> str:
    """Upper-case and drop the separators '-', '.' and whitespace."""
    return re.sub(r"[-.\s]", "", s.upper())


def correct_head(head: str) -> str:
    """Position-aware repair of province + series (D6).

    chars 0-1 are the province code -> digits; char 2 is the series letter ->
    letter; char 3 (motorbike series, e.g. the 1 of 59X1) may be a digit or a
    letter, so it is left as read. Shorter strings are repaired as far as they go.
    """
    chars = list(head)
    for i in (0, 1):
        if i < len(chars):
            chars[i] = to_digit(chars[i])
    if len(chars) > 2:
        chars[2] = to_letter(chars[2])
    return "".join(chars)


def correct_number(number: str) -> str:
    """The number part is digits only."""
    return "".join(to_digit(c) for c in number)


# ---------------------------------------------------------------- grammar
def head_pattern(cfg: PostprocessConfig) -> "re.Pattern[str]":
    """[2 digits][series letter][optional series letter or digit] (series from config)."""
    if not cfg.series_letters:
        raise ValueError("postprocess.series_letters must not be empty")
    letters = re.escape(cfg.series_letters)
    return re.compile(r"^(?P<prov>\d{2})(?P<series>[" + letters
                      + r"][" + letters + r"0-9]?)$")


def number_pattern(cfg: PostprocessConfig) -> "re.Pattern[str]":
    lo, hi = cfg.number_len
    return re.compile(r"^\d{" + f"{lo},{hi}" + r"}$")


def format_number(number: str) -> str:
    """123.45 for five digits, unchanged otherwise (also for invalid numbers)."""
    if len(number) == _DOTTED_LEN and number.isdigit():
        return number[:_DOT_AFTER] + "." + number[_DOT_AFTER:]
    return number


# ---------------------------------------------------------------- splitting
def split_head_number(raw: RawText, layout: str,
                      cfg: PostprocessConfig) -> Tuple[str, str]:
    """Split the OCR rows into (head, number), BEFORE any character repair.

    two_row with two rows -> row 1 is the head, row 2 the number.
    Otherwise the first row is split at its first '-' ("30A-123.45"). If the dash
    was lost, the last 5 (then 4) characters are the number when the rest still
    looks like a head after repair ("30A12345"); the digit counts come from
    `cfg.number_len`. If nothing fits, (all text, "") is returned and the plate
    is reported invalid. No rows -> ("", "").
    """
    rows: Sequence[str] = [r or "" for r in raw.rows]
    if not rows:
        return "", ""
    if layout == LAYOUT_TWO_ROW and len(rows) == 2:
        return rows[0], rows[1]
    s = rows[0].upper()
    if "-" in s:
        head, number = s.split("-", 1)
        return head, number
    c = clean(s)
    pattern = head_pattern(cfg)
    lo, hi = cfg.number_len
    for n in range(hi, lo - 1, -1):
        if len(c) <= n:
            continue
        head, number = c[:-n], c[-n:]
        if correct_number(number).isdigit() and pattern.match(correct_head(head)):
            return head, number
    return c, ""


# ---------------------------------------------------------------- confidence
def mean_confidence(confs: Sequence[float]) -> float:
    """Mean OCR row confidence in [0, 1]; empty or non-finite -> 0.0."""
    vals: List[float] = [float(c) for c in confs]
    if not vals:
        return 0.0
    mean = sum(vals) / len(vals)
    return min(max(mean, 0.0), 1.0) if math.isfinite(mean) else 0.0


# ---------------------------------------------------------------- public API
def postprocess(raw: RawText, layout: str,
                cfg: PostprocessConfig) -> PlateResult:
    """Stage 4: ``RawText`` -> ``PlateResult`` (``cfg`` = ``Config.postprocess``).

    Order matters (D5, D6): split head/number by layout, remove separators,
    repair characters by position, then validate the grammar and the province
    table. Reports the FIRST failing check as `reason` (empty_text, bad_head,
    bad_number, unknown_province). `text` is "head-number" (5 digits as 123.45),
    best effort also for an invalid plate, and "" only when nothing was read.
    `valid` says the plate fits the grammar and the province exists; it does not
    prove the characters are right (a lost digit can still give a valid plate).
    `cfg.min_confidence` is not applied here: callers threshold `conf`.
    """
    conf = mean_confidence(raw.row_conf)
    head_raw, number_raw = split_head_number(raw, layout, cfg)
    head = correct_head(clean(head_raw))
    number = correct_number(clean(number_raw))
    if not head and not number:
        return PlateResult(text="", valid=False, conf=conf, reason=REASON_EMPTY)

    m = head_pattern(cfg).match(head)
    number_ok = number_pattern(cfg).match(number) is not None
    province = m.group("prov") if m else ""
    series = m.group("series") if m else ""
    if m is None:
        reason = REASON_BAD_HEAD
    elif not number_ok:
        reason = REASON_BAD_NUMBER
    elif province not in cfg.province_codes:
        reason = REASON_UNKNOWN_PROVINCE
    else:
        reason = ""

    shown = format_number(number)
    text = head + "-" + shown if shown else head
    return PlateResult(text=text, valid=reason == "", province=province,
                       series=series, number=shown, conf=conf, reason=reason)