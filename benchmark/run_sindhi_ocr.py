"""Read the Sindhi OCR Benchmark with this repository's page pipeline (ocr_page.py): straighten, find the
lines with the line detector, read each line. Every image goes through the full pipeline, also the
single-line images. Greedy decoding, no word correction.

    OCR_HEIGHT=48 python benchmark/run_sindhi_ocr.py <benchmark folder> <out.tsv> --weights model/weights/ocr_48px.pt

Writes file_name <TAB> text (lines joined by a literal \\n); score it with benchmark/score.py.
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from layout.orient import straighten  # noqa: E402
from linedet.detect import LineDetector, reading_order  # noqa: E402
from model.charset import Charset  # noqa: E402
from ocr_page import crops, load_reader, read_lines  # noqa: E402

NL = chr(92) + "n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("benchmark")
    ap.add_argument("out")
    ap.add_argument("--weights", default=str(ROOT / "model" / "weights" / "ocr_48px.pt"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    device = a.device
    cs = Charset()
    model = load_reader(Path(a.weights), device)
    detector = LineDetector(device=device)
    root = Path(a.benchmark)
    rows = list(csv.DictReader(open(root / "metadata.csv", encoding="utf-8")))
    started = time.time()
    with open(a.out, "w", encoding="utf-8", newline="", buffering=1) as f:
        for n, r in enumerate(rows, 1):
            gray = cv2.imdecode(np.fromfile(str(root / r["file_name"]), np.uint8), cv2.IMREAD_GRAYSCALE)
            gray, _info = straighten(gray)
            lines = [line for block in reading_order(detector.detect(gray)) for line in block]
            texts = read_lines(model, cs, crops(gray, lines), device) if lines else []
            f.write(r["file_name"] + "\t" + NL.join(t.replace("\t", " ") for t in texts if t.strip()) + "\n")
            if n % 200 == 0:
                print(f"{n}/{len(rows)}  {(time.time() - started) / n:.2f} s per image", flush=True)
    print(f"{len(rows)} images in {time.time() - started:.0f} s ({device})")


if __name__ == "__main__":
    main()
