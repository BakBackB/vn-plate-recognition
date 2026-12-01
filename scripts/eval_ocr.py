"""eval_ocr.py — score Stage 3 on a hand-labelled sheet (§10).

    python scripts/eval_ocr.py --labels data/ocr_eval/labels.csv --crops outputs
    python scripts/eval_ocr.py --labels labels.csv labels_new.csv --split dev      # tune on dev
    python scripts/eval_ocr.py --labels labels.csv labels_new.csv --split holdout  # final check only

Scores: A = old engine (recognize, plain), each preprocessing variant with the
readtext engine, SELECT = what read_plate returns with config.variants, and
GATE 2 = what the OCR quality gate (recognizer.check_ocr_quality) would keep.
Crops are looked up as <crops>/stage3_<id>.png or <crops>/<id>.png; the rect
(sharpness) as <crops>/rect_<id>.png or <crops>/<id>_rect.png when present.
Labels that are not plate text ("blur", "obscured", readable=0) are the
unreadable crops: they are excluded from CER but used to check that gate 2
rejects them.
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
from vnplate.recognizer import (VARIANTS, check_ocr_quality, load_recognizer,  # noqa: E402
                                read_candidates, select_candidate, sharpness,
                                strip_separators)
from vnplate.schemas import PlateImage, RawText                              # noqa: E402
from vnplate.utils.metrics import levenshtein                                # noqa: E402
from vnplate.utils.splits import DEFAULT_HOLDOUT_FRAC, split_of               # noqa: E402
from vnplate.utils.quality_report import count_reasons, format_reason_stats  # noqa: E402


def load_labels(path: Path):
    with open(path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh, skipinitialspace=True):
            yield {k.strip(): (v or "").strip() for k, v in r.items() if k}


def read_label_rows(paths, split="all", holdout_frac=DEFAULT_HOLDOUT_FRAC):
    """Label rows from one or more CSVs, minus rows that must not be scored.

    * `verified` column present and 0: an OCR pre-fill nobody has checked
      (scoring it would measure the OCR against itself);
    * `split` != all: keep only the dev or holdout side (column `split` when the
      sheet has it, else the same hash rule as scripts/label_assist.py).
    Later files win over earlier ones for the same crop id.
    """
    rows = {}
    for path in paths:
        for r in load_labels(Path(path)):
            if r.get("verified", "1") == "0":
                continue
            rows[re.sub(r"^(deskew_|stage3_)", "", Path(r["file"]).stem)] = r
    out = []
    for stem, r in rows.items():
        side = r.get("split") or split_of(stem, holdout_frac)
        if split == "all" or side == split:
            out.append(r)
    return out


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
    ap.add_argument("--labels", nargs="+", default=["data/ocr_eval/labels.csv"],
                    help="one or more label CSVs (later files override earlier ones)")
    ap.add_argument("--split", choices=["all", "dev", "holdout"], default="all",
                    help="dev = tune on this; holdout = look at it only for the final check")
    ap.add_argument("--holdout-frac", type=float, default=DEFAULT_HOLDOUT_FRAC)
    ap.add_argument("--crops", default="outputs")
    args = ap.parse_args()

    cfg = load_config()
    rcfg, qcfg = cfg.recognizer, cfg.quality
    ocr = load_recognizer()
    crops = ROOT / args.crops
    tau = cfg.preprocess.layout_ratio_threshold

    items, junk, missing = [], [], []
    for r in read_label_rows([ROOT / p for p in args.labels], args.split, args.holdout_frac):
        t1, t2 = r.get("row1", ""), r.get("row2", "")
        # unreadable = marked readable=0, empty, or a note such as "blur" /
        # "obscured" instead of plate text (anything outside the OCR alphabet)
        unreadable = (r.get("readable", "1") == "0" or not (t1 or t2)
                      or any(c not in rcfg.alphabet for c in t1 + t2))
        stem = re.sub(r"^(deskew_|stage3_)", "", Path(r["file"]).stem)
        gray_path = find_file(crops, [f"stage3_{stem}.png", f"{stem}.png", r["file"]])
        if gray_path is None:
            missing.append(r["file"]); continue
        gray = cv2.imread(str(gray_path), cv2.IMREAD_GRAYSCALE)
        rect_path = find_file(crops, [f"rect_{stem}.png", f"{stem}_rect.png"])
        rect = cv2.imread(str(rect_path)) if rect_path else cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        if unreadable:
            layout = "one_row" if gray.shape[1] / gray.shape[0] >= tau else "two_row"
            junk.append((stem, PlateImage(rect=rect, gray=gray, layout=layout)))
            continue
        layout = "two_row" if t2 else "one_row"
        items.append((stem, PlateImage(rect=rect, gray=gray, layout=layout),
                      [t for t in (t1, t2) if t], sharpness(rect)))

    print(f"split={args.split} (holdout fraction {args.holdout_frac})")
    print(f"{len(items)} labelled crops scored, {len(junk)} unreadable: {[s for s, _ in junk]}")
    if missing:
        print("missing crops:", missing)
    print("sharpness (Laplacian var of rect, canvas size):")
    for stem, _, truth, sh in items:
        print(f"  {stem:14s} {sh:9.1f}")
    print()

    # name -> list of (stem, pred_rows, truth_rows, layout, penalty)
    results = {"A recognize/plain": [], **{f"{v}": [] for v in VARIANTS}, "SELECT": []}
    selected = {}
    legacy = replace(rcfg, engine="recognize", variants=("plain",))
    every = replace(rcfg, engine="readtext", variants=VARIANTS)
    for stem, plate, truth, _ in items:
        old = read_candidates(plate, ocr, legacy)[0]
        results["A recognize/plain"].append((stem, old.rows, truth, plate.layout, old.penalty))
        cands = read_candidates(plate, ocr, every)
        for c in cands:
            results[c.variant].append((stem, c.rows, truth, plate.layout, c.penalty))
        chosen = select_candidate([c for c in cands if c.variant in rcfg.variants], rcfg)
        results["SELECT"].append((stem, chosen.rows, truth, plate.layout, chosen.penalty))
        selected[stem] = RawText(rows=chosen.rows, row_conf=chosen.confs)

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

    # ---------------------------------------------------------------- gate 2
    print("=== GATE 2 on SELECT")
    kept_pairs, lost_good, reasons = [], [], []
    for stem, plate, truth, _ in items:
        verdict = check_ocr_quality(selected[stem], plate.layout, rcfg, qcfg)
        reasons.append(verdict.reason)
        pred = [strip_separators(x) for x in selected[stem].rows]
        tru = [strip_separators(x) for x in truth]
        if verdict.ok:
            kept_pairs += list(zip(pred, tru))
            tag = "KEEP  "
        else:
            tag = f"DROP:{verdict.reason}"
            if pred == tru:
                lost_good.append(stem)
        print(f"  {stem:14s} {tag:22s} mean_conf={verdict.metrics['mean_conf']:.2f} "
              f"min_conf={verdict.metrics['min_conf']:.2f}  {'  '.join(selected[stem].rows)}")
    print(format_reason_stats(len(items), count_reasons(reasons)))
    if kept_pairs:
        ex = sum(p == t for p, t in kept_pairs)
        print(f"  kept rows: CER={cer_of(kept_pairs):.3f}  row-exact={ex}/{len(kept_pairs)}")
    print(f"  fully correct plates dropped by the gate: {lost_good}")

    if junk:
        print("\n=== GATE 2 on the unreadable crops (should all be rejected)")
        accepted = []
        for stem, plate in junk:
            cand = select_candidate(read_candidates(plate, ocr, rcfg), rcfg)
            raw = RawText(rows=cand.rows, row_conf=cand.confs)
            verdict = check_ocr_quality(raw, plate.layout, rcfg, qcfg)
            if verdict.ok:
                accepted.append(stem)
            print(f"  {stem:14s} {'KEEP (wrong!)' if verdict.ok else 'DROP:' + verdict.reason:22s} {raw.rows}")
        print(f"  rejected {len(junk) - len(accepted)}/{len(junk)}; wrongly kept: {accepted}")


if __name__ == "__main__":
    main()