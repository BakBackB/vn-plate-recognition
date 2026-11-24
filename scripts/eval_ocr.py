"""eval_ocr.py — score Stage 3 on a hand-labelled sheet (§10).

    python scripts/eval_ocr.py --labels data/ocr_eval/labels.csv --crops outputs

Scores: A = old engine (recognize, plain), each preprocessing variant with the
readtext engine, and SELECT = what read_plate returns with config.variants.
Crops are looked up as <crops>/stage3_<id>.png or <crops>/<id>.png; the rect
(sharpness) as <crops>/rect_<id>.png or <crops>/<id>_rect.png when present.
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import Counter
from dataclasses import replace
from difflib import SequenceMatcher
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vnplate.config import load_config                                       # noqa: E402
from vnplate.recognizer import (VARIANTS, length_penalty, load_recognizer,    # noqa: E402
                                read_candidates, select_candidate, sharpness,
                                strip_separators)
from vnplate.schemas import PlateImage                                       # noqa: E402
from vnplate.utils.metrics import levenshtein                                # noqa: E402


def load_labels(path: Path):
    with open(path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh, skipinitialspace=True):
            yield {k.strip(): (v or "").strip() for k, v in r.items() if k}


def find_file(folder: Path, names):
    for n in names:
        if (folder / n).exists():
            return folder / n
    return None


def confusions(pairs):
    cnt = Counter()
    for pred, truth in pairs:
        for op, i1, i2, j1, j2 in SequenceMatcher(None, truth, pred).get_opcodes():
            if op == "replace":
                cnt.update(f"{t}->{p}" for t, p in zip(truth[i1:i2], pred[j1:j2]))
            elif op == "delete":
                cnt.update(f"{t}->(lost)" for t in truth[i1:i2])
            elif op == "insert":
                cnt.update(f"(extra)->{p}" for p in pred[j1:j2])
    return cnt


def cer_of(pairs) -> float:
    return sum(levenshtein(p, t) for p, t in pairs) / max(sum(len(t) for _, t in pairs), 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="data/ocr_eval/labels.csv")
    ap.add_argument("--crops", default="outputs")
    args = ap.parse_args()

    cfg = load_config()
    rcfg = cfg.recognizer
    ocr = load_recognizer()
    crops = ROOT / args.crops

    items, skipped = [], []
    for r in load_labels(ROOT / args.labels):
        t1, t2 = r.get("row1", ""), r.get("row2", "")
        if r.get("readable", "1") == "0" or not (t1 or t2):
            skipped.append(r["file"]); continue
        stem = re.sub(r"^(deskew_|stage3_)", "", Path(r["file"]).stem)
        gray_path = find_file(crops, [f"stage3_{stem}.png", f"{stem}.png", r["file"]])
        if gray_path is None:
            print("missing crop:", r["file"]); continue
        gray = cv2.imread(str(gray_path), cv2.IMREAD_GRAYSCALE)
        rect_path = find_file(crops, [f"rect_{stem}.png", f"{stem}_rect.png"])
        rect = cv2.imread(str(rect_path)) if rect_path else cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        layout = "two_row" if t2 else "one_row"
        items.append((stem, PlateImage(rect=rect, gray=gray, layout=layout),
                      [t for t in (t1, t2) if t], sharpness(rect)))

    print(f"{len(items)} labelled crops scored, {len(skipped)} skipped: {skipped}")
    print("sharpness (Laplacian var of rect; pick recognizer.min_sharpness from this):")
    for stem, _, truth, sh in items:
        print(f"  {stem:14s} {sh:9.1f}")
    print()

    # name -> list of (pred_rows, truth_rows, layout, penalty)
    results = {"A recognize/plain": [], **{f"{v}": [] for v in VARIANTS}, "SELECT": []}
    legacy = replace(rcfg, engine="recognize", variants=("plain",))
    every = replace(rcfg, engine="readtext", variants=VARIANTS)
    for stem, plate, truth, _ in items:
        old = read_candidates(plate, ocr, legacy)[0]
        results["A recognize/plain"].append((stem, old.rows, truth, plate.layout, old.penalty))
        cands = read_candidates(plate, ocr, every)
        for c in cands:
            results[c.variant].append((stem, c.rows, truth, plate.layout, c.penalty))
        chosen = select_candidate([c for c in cands if c.variant in rcfg.variants])
        results["SELECT"].append((stem, chosen.rows, truth, plate.layout, chosen.penalty))

    for name, rows in results.items():
        print(f"=== {name}")
        pairs, plausible = [], 0
        for stem, pred, truth, layout, pen in rows:
            shown = []
            for p, t in zip(pred, truth):
                p, t = strip_separators(p), strip_separators(t)
                pairs.append((p, t)); shown.append(f"{p or '∅'}|{t}")
            plausible += pen == 0
            print(f"  {stem:14s} {'fits ' if pen == 0 else 'LEN!!'} {'  '.join(shown)}")
        exact = sum(p == t for p, t in pairs)
        print(f"  CER={cer_of(pairs):.3f}  row-exact={exact}/{len(pairs)}  "
              f"length-plausible={plausible}/{len(rows)}")
        print("  top confusions:", confusions(pairs).most_common(8), "\n")


if __name__ == "__main__":
    main()