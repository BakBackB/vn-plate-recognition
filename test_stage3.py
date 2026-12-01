"""Batch Stage 1 -> 2 -> 3 on validation images, with both quality gates.

    python test_stage3.py              # gates drop bad plates before / after OCR
    python test_stage3.py --read-rejected   # still read gate-1 rejects (to calibrate thresholds)
    python test_stage3.py --all             # EVERY image: crops for labelling (default: every 5th of the first 50)
    python test_stage3.py --start 50 --stop 400 --step 2
"""
import argparse
import glob
import os

import cv2

from src.vnplate.config import load_config
from src.vnplate.detector import detect_plates, load_detector
from src.vnplate.preprocess import check_plate_quality, classify_layout, preprocess_plate
from src.vnplate.recognizer import check_ocr_quality, load_recognizer, read_candidates, read_plate
from src.vnplate.utils.geometry import order_corners
from src.vnplate.utils.quality_report import count_reasons, format_reason_stats

ap = argparse.ArgumentParser()
ap.add_argument("--images", default="data/dataset_resplit/images/val/*.png")
ap.add_argument("--read-rejected", action="store_true", help="run OCR on gate-1 rejects too")
ap.add_argument("--start", type=int, default=0)
ap.add_argument("--stop", type=int, default=50, help="default 50 keeps the old quick run")
ap.add_argument("--step", type=int, default=5)
ap.add_argument("--all", action="store_true", help="every image (start 0, no stop, step 1)")
args = ap.parse_args()
if args.all:
    args.start, args.stop, args.step = 0, None, 1

cfg = load_config()
model = load_detector(cfg.detector)
ocr = load_recognizer()
os.makedirs("outputs", exist_ok=True)

total, reasons, kept = 0, [], []
kept_count = 0
for p in sorted(glob.glob(args.images))[args.start:args.stop:args.step]:
    name = os.path.basename(p).replace(".png", "")
    img = cv2.imread(p)
    for i, det in enumerate(detect_plates(img, model, cfg.detector)):
        total += 1
        gate1 = check_plate_quality(img, det.corners, cfg.quality, cfg.preprocess, det.layout)
        m = gate1.metrics
        by_ratio = classify_layout(order_corners(det.corners), cfg.preprocess.layout_ratio_threshold)
        print(f"\n{name}_{i} det={det.conf:.2f} class_layout={det.layout} ratio_layout={by_ratio}"
              + (f"   <-- class and ratio disagree" if det.layout not in (None, by_ratio) else ""))
        if m:
            print(f"   {m['width']:.0f}x{m['height']:.0f}px aspect={m['aspect']:.2f} "
                  f"border={m['border_distance']:.0f}px blur={m['blur_score']:.1f}")
        if not gate1.ok:
            reasons.append(gate1.reason)
            print(f"   REJECT (gate 1): {gate1.reason}")
            if not args.read_rejected:
                continue

        plate = preprocess_plate(img, det.corners, cfg.preprocess, layout_hint=det.layout)
        for c in read_candidates(plate, ocr, cfg.recognizer):
            print(f"   {c.variant:13s} len_penalty={c.penalty} conf={c.mean_conf:.2f} {c.rows}")
        raw = read_plate(plate, ocr, cfg.recognizer)
        cv2.imwrite(f"outputs/stage3_{name}_{i}.png", plate.gray)
        cv2.imwrite(f"outputs/rect_{name}_{i}.png", plate.rect)
        if not gate1.ok:                      # only read for calibration
            print("   (not counted)", raw)
            continue
        gate2 = check_ocr_quality(raw, plate.layout, cfg.recognizer, cfg.quality)
        reasons.append(gate2.reason)
        if gate2.ok:
            kept.append((name, i, raw))
            kept_count += 1
            if kept_count >= 100:
                break
        print(f"   -> {raw}  " + ("KEEP" if gate2.ok else f"REJECT (gate 2): {gate2.reason}"))

print("\n" + format_reason_stats(total, count_reasons(reasons)))
print("kept plates:")
for name, i, raw in kept:
    print(f"  {name}_{i}: {raw.rows}")