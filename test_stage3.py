import glob
import cv2
from src.vnplate.config import load_config
from src.vnplate.detector import load_detector, detect_plates
from src.vnplate.preprocess import preprocess_plate
from src.vnplate.recognizer import load_recognizer, read_plate

cfg = load_config()
model = load_detector(cfg.detector)
ocr = load_recognizer()

paths = sorted(glob.glob("data/dataset_resplit/images/val/*.png"))[:150:5]
for p in paths:
    img = cv2.imread(p)
    for det in detect_plates(img, model, cfg.detector):
        plate = preprocess_plate(img, det.corners, cfg.preprocess)
        raw = read_plate(plate, ocr, cfg.recognizer)
        print(p.split("/")[-1], round(det.conf, 2), plate.layout, raw)
        cv2.imwrite("outputs/stage3_" + p.split("/")[-1], plate.gray)  # inspect what OCR saw