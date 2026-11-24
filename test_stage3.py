import glob
import os

import cv2

from src.vnplate.config import load_config
from src.vnplate.detector import load_detector, detect_plates
from src.vnplate.preprocess import classify_layout, preprocess_plate
from src.vnplate.recognizer import load_recognizer, read_candidates, read_plate, select_candidate
from src.vnplate.utils.geometry import order_corners

cfg = load_config()
model = load_detector(cfg.detector)
ocr = load_recognizer()
os.makedirs("outputs", exist_ok=True)

paths = sorted(glob.glob("data/dataset_resplit/images/val/*.png"))[:50:5]
for p in paths:
    name = os.path.basename(p).replace(".png", "")
    img = cv2.imread(p)
    for i, det in enumerate(detect_plates(img, model, cfg.detector)):
        by_ratio = classify_layout(order_corners(det.corners), cfg.preprocess.layout_ratio_threshold)
        plate = preprocess_plate(img, det.corners, cfg.preprocess, layout_hint=det.layout)
        flag = "" if det.layout in (None, by_ratio) else "   <-- class and ratio disagree"
        print(f"\n{name}_{i} det={det.conf:.2f} class_layout={det.layout} ratio_layout={by_ratio}{flag}")
        cands = read_candidates(plate, ocr, cfg.recognizer)
        for c in cands:
            print(f"   {c.variant:13s} len_penalty={c.penalty} conf={c.mean_conf:.2f} {c.rows}")
        print("   ->", read_plate(plate, ocr, cfg.recognizer))
        cv2.imwrite(f"outputs/stage3_{name}_{i}.png", plate.gray)
        cv2.imwrite(f"outputs/rect_{name}_{i}.png", plate.rect)