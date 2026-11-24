import glob
import cv2
import numpy as np
from src.vnplate.config import load_config
from src.vnplate.recognizer import load_recognizer, read_plate, split_rows
from src.vnplate.schemas import PlateImage

cfg = load_config()
ocr = load_recognizer()
alphabet = cfg.recognizer.alphabet


def shear(gray, s):
    """x' = x + s*(y - h/2): lean the row upright (white fill)."""
    h, w = gray.shape
    m = np.float32([[1, s, -s * h / 2], [0, 1, 0]])
    return cv2.warpAffine(gray, m, (w, h), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=255)


def best_shear(gray):
    """Pick the shear whose column ink profile is sharpest (most upright)."""
    _, ink = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    best_s, best_v = 0.0, -1.0
    for s in np.arange(-0.5, 0.51, 0.05):
        sheared = shear((1 - ink).astype(np.uint8) * 255, s)
        v = float(np.var((sheared < 128).sum(axis=0)))
        if v > best_v:
            best_s, best_v = float(s), v
    return best_s


def read_one_row(row, layout="one_row"):
    p = PlateImage(rect=cv2.cvtColor(row, cv2.COLOR_GRAY2BGR), gray=row, layout=layout)
    raw = read_plate(p, ocr, cfg.recognizer)
    return raw.rows[0], round(raw.row_conf[0], 2)


for path in sorted(glob.glob("outputs/stage3_*.png")):
    gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    print("\n==", path)
    rows = split_rows(gray, "two_row")

    e = []
    for r in rows:
        s = best_shear(r)
        e.append((round(s, 2),) + read_one_row(shear(r, s)))
    print("E deskew (shear, text, conf):", e)

    f = []
    for r in rows:
        d = ocr.readtext(r, allowlist=alphabet, detail=1)
        d.sort(key=lambda t: min(pt[0] for pt in t[0]))
        f.append("".join(t for _, t, _ in d))
    print("F readtext per row          :", f)
    cv2.imwrite(path.replace("stage3_", "deskew_"),
                np.vstack([shear(r, best_shear(r)) for r in rows]))