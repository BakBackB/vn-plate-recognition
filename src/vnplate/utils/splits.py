"""splits.py — deterministic dev / holdout split of labelled crops.

The split is decided by a hash of the SOURCE image name (the crop id without the
trailing `_<plate index>`), so every plate of one photo lands on the same side
(no leakage between dev and holdout, §10 "split by scene, never by frame") and
the assignment never changes when more labels are added.
"""
from __future__ import annotations

import hashlib
import re

DEV = "dev"
HOLDOUT = "holdout"
DEFAULT_HOLDOUT_FRAC = 0.3
_PREFIXES = re.compile(r"^(deskew_|stage3_|rect_)")
_PLATE_INDEX = re.compile(r"_\d$")            # 'img_00_0' -> 'img_00'; 'Dieu_0076' untouched


def source_key(stem: str) -> str:
    """Crop id -> name of the photo it came from."""
    stem = _PREFIXES.sub("", stem)
    stem = re.sub(r"\.(png|jpg|jpeg)$", "", stem, flags=re.IGNORECASE)
    return _PLATE_INDEX.sub("", stem)


def split_of(stem: str, holdout_frac: float = DEFAULT_HOLDOUT_FRAC) -> str:
    """'dev' or 'holdout', stable for a given source image and fraction."""
    if not 0.0 <= holdout_frac < 1.0:
        raise ValueError("holdout_frac must be in [0, 1)")
    h = int(hashlib.md5(source_key(stem).encode("utf-8")).hexdigest(), 16) % 10000
    return HOLDOUT if h < holdout_frac * 10000 else DEV
