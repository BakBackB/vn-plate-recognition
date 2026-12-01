"""label_assist.py — build a labelling sheet for MORE crops, pre-filled by the OCR.

    python test_stage3.py --all                      # 1) make crops for every image
    python scripts/label_assist.py --n 100           # 2) sheet with 100 unlabelled crops
    # 3) open data/ocr_eval/labels_todo.csv next to the crop images, correct
    #    row1/row2 (and `readable`), then set verified=1 on every row you checked
    python scripts/eval_ocr.py --labels data/ocr_eval/labels.csv data/ocr_eval/labels_todo.csv --split dev

Why verified: the pre-filled text is the OCR's own guess. A row stays verified=0
until a human confirms it, and eval_ocr.py ignores verified=0 rows, so the OCR is
never scored against itself. Check every pre-filled character against the image.

Crops are chosen evenly across sharpness inside each layout (BSD / BSV), not only
the easy ones, and crops already in the label files are skipped. Each row gets a
`split` (dev / holdout) from the source image name (scripts/eval_ocr.py --split):
tune on dev, look at holdout only for the final check.
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vnplate.config import load_config                                       # noqa: E402
from vnplate.recognizer import load_recognizer, read_plate, sharpness         # noqa: E402
from vnplate.schemas import LAYOUT_ONE_ROW, LAYOUT_TWO_ROW, PlateImage       # noqa: E402
from vnplate.utils.splits import DEFAULT_HOLDOUT_FRAC, split_of               # noqa: E402

FIELDS = ["file", "row1", "row2", "readable", "verified", "split",
          "layout", "sharpness", "ocr_conf"]


def stem_of(name: str) -> str:
    return re.sub(r"^(deskew_|stage3_)", "", Path(name).stem)


def labelled_stems(paths: Sequence[Path]) -> set:
    done = set()
    for p in paths:
        if p.exists():
            with open(p, newline="", encoding="utf-8") as fh:
                for r in csv.DictReader(fh, skipinitialspace=True):
                    if r.get("file"):
                        done.add(stem_of(r["file"].strip()))
    return done


def layout_of(gray: np.ndarray, tau: float) -> str:
    """Crops are canvas-sized, so their aspect ratio tells the layout."""
    return LAYOUT_ONE_ROW if gray.shape[1] / gray.shape[0] >= tau else LAYOUT_TWO_ROW


def pick_stratified(pool: List[Dict[str, Any]], n: int) -> List[Dict[str, Any]]:
    """n items spread evenly over sharpness within each layout.

    The quota of a layout follows its share of the pool (at least 1), and items
    are taken at evenly spaced ranks of the sharpness order, so blurry, medium
    and sharp crops are all represented. Deterministic.
    """
    if n <= 0 or not pool:
        return []
    if n >= len(pool):
        return sorted(pool, key=lambda c: c["stem"])
    chosen: List[Dict[str, Any]] = []
    for layout in (LAYOUT_ONE_ROW, LAYOUT_TWO_ROW):
        group = sorted((c for c in pool if c["layout"] == layout),
                       key=lambda c: (c["sharpness"], c["stem"]))
        if not group:
            continue
        quota = min(len(group), max(1, round(n * len(group) / len(pool))))
        idx = sorted({int(round(i)) for i in np.linspace(0, len(group) - 1, quota)})
        chosen.extend(group[i] for i in idx)
    return sorted(chosen, key=lambda c: c["stem"])


def build_rows(items: Sequence[Dict[str, Any]], ocr: Optional[Any], rcfg: Any,
               holdout_frac: float) -> List[Dict[str, str]]:
    """Sheet rows; `ocr=None` leaves row1/row2 empty (no pre-fill)."""
    rows = []
    for c in items:
        row1 = row2 = conf = ""
        if ocr is not None:
            plate = PlateImage(rect=c["rect"], gray=c["gray"], layout=c["layout"])
            raw = read_plate(plate, ocr, rcfg)
            row1 = raw.rows[0]
            row2 = raw.rows[1] if len(raw.rows) > 1 else ""
            conf = f"{sum(raw.row_conf) / max(len(raw.row_conf), 1):.2f}"
        rows.append({"file": f"{c['stem']}.png", "row1": row1, "row2": row2,
                     "readable": "1", "verified": "0",
                     "split": split_of(c["stem"], holdout_frac),
                     "layout": c["layout"], "sharpness": f"{c['sharpness']:.1f}",
                     "ocr_conf": conf})
    return rows


def collect_pool(crops: Path, skip: set, tau: float) -> List[Dict[str, Any]]:
    pool = []
    for path in sorted(crops.glob("stage3_*.png")):
        stem = stem_of(path.name)
        if stem in skip:
            continue
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if gray is None or gray.size == 0:
            continue
        rect_path = crops / f"rect_{stem}.png"
        rect = cv2.imread(str(rect_path)) if rect_path.exists() else None
        if rect is None:
            rect = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        pool.append({"stem": stem, "gray": gray, "rect": rect,
                     "layout": layout_of(gray, tau), "sharpness": sharpness(rect)})
    return pool


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--crops", default="outputs", help="folder with stage3_<id>.png (from test_stage3.py)")
    ap.add_argument("--labels", nargs="*", default=["data/ocr_eval/labels.csv"],
                    help="existing label files; their crops are skipped")
    ap.add_argument("--out", default="data/ocr_eval/labels_todo.csv")
    ap.add_argument("--n", type=int, default=100, help="how many crops to put on the sheet")
    ap.add_argument("--no-prefill", action="store_true", help="leave row1/row2 empty")
    ap.add_argument("--holdout-frac", type=float, default=DEFAULT_HOLDOUT_FRAC)
    ap.add_argument("--force", action="store_true", help="overwrite an existing sheet")
    args = ap.parse_args()

    out = ROOT / args.out
    if out.exists() and not args.force:
        print(f"{out} exists (it may hold your corrections); use --force to overwrite", file=sys.stderr)
        return 2
    cfg = load_config()
    pool = collect_pool(ROOT / args.crops, labelled_stems([ROOT / p for p in args.labels]),
                        cfg.preprocess.layout_ratio_threshold)
    if not pool:
        print(f"no unlabelled stage3_*.png crops in {ROOT / args.crops}; run: python test_stage3.py --all")
        return 1
    items = pick_stratified(pool, args.n)
    ocr = None if args.no_prefill else load_recognizer()
    rows = build_rows(items, ocr, cfg.recognizer, args.holdout_frac)

    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    sides = [r["split"] for r in rows]
    print(f"{len(pool)} unlabelled crops available, {len(rows)} on the sheet "
          f"({sides.count('dev')} dev / {sides.count('holdout')} holdout) -> {out}")
    print("Correct row1/row2 against the image, set readable=0 for unreadable crops, "
          "then verified=1. Unverified rows are ignored by eval_ocr.py.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
