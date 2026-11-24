import glob
import cv2
import numpy as np
from src.vnplate.config import load_config
from src.vnplate.recognizer import load_recognizer, read_plate, split_rows
from src.vnplate.schemas import PlateImage
from dataclasses import replace

cfg = load_config()
ocr = load_recognizer()


def trim(gray, frac=0.08):
    h, w = gray.shape
    dy, dx = int(h * frac), int(w * frac)
    return np.ascontiguousarray(gray[dy:h - dy, dx:w - dx])


for path in sorted(glob.glob("outputs/stage3_*.png")):
    gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    plate = PlateImage(rect=cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR),
                       gray=gray, layout="two_row")
    print("\n==", path)
    print("A current   :", read_plate(plate, ocr, cfg.recognizer))

    rows = split_rows(gray, "two_row")
    trimmed = PlateImage(rect=plate.rect, gray=gray, layout="two_row")
    # B: trim each row, then reuse the normal path via a one-row plate
    outs = [read_plate(PlateImage(rect=plate.rect, gray=trim(r), layout="one_row"),
                       ocr, cfg.recognizer) for r in rows]
    print("B trimmed   :", [o.rows[0] for o in outs], [round(o.row_conf[0], 2) for o in outs])

    cfg64 = replace(cfg.recognizer, row_height=64)
    print("C height 64 :", read_plate(plate, ocr, cfg64))

    d = ocr.readtext(gray, allowlist=cfg.recognizer.alphabet, detail=1)
    print("D readtext  :", [(t, round(c, 2)) for _, t, c in d])