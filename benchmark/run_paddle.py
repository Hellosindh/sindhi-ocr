"""Read a benchmark folder (metadata.csv) with PaddleOCR 3.x, lang="sd" (PP-OCRv5_server_det +
arabic_PP-OCRv5_mobile_rec). Document orientation, unwarping and text-line orientation are off (with them on,
single-line images were rotated and read as garbage); oneDNN is off (Windows error). Boxes are grouped into
rows top to bottom, each row right to left; rows are joined with a literal backslash-n.
Usage: <paddle venv python> -I -X utf8 benchmark/run_paddle.py <benchmark folder> <out.tsv>   (resumable)"""
import csv
import os
import sys
import time

import numpy as np
from PIL import Image
from paddleocr import PaddleOCR

NL = chr(92) + "n"  # literal \n between rows, so each image stays on one TSV line


def order(texts, boxes):
    items = sorted(zip(texts, boxes), key=lambda tb: (tb[1][1] + tb[1][3]) / 2)
    rows = []
    for t, b in items:
        cy = (b[1] + b[3]) / 2
        if rows and abs(cy - rows[-1]["cy"]) < 0.5 * max(b[3] - b[1], rows[-1]["h"]):
            rows[-1]["w"].append((t, b))
            continue
        rows.append({"cy": cy, "h": b[3] - b[1], "w": [(t, b)]})
    return NL.join(" ".join(t for t, b in sorted(r["w"], key=lambda tb: -tb[1][2])) for r in rows)


def main():
    root, out = sys.argv[1], sys.argv[2]
    done = set()
    if os.path.exists(out):
        done = {l.split("\t", 1)[0] for l in open(out, encoding="utf-8") if "\t" in l}
    ocr = PaddleOCR(lang="sd", enable_mkldnn=False, use_doc_orientation_classify=False,
                    use_doc_unwarping=False, use_textline_orientation=False)
    rows = list(csv.DictReader(open(os.path.join(root, "metadata.csv"), encoding="utf-8")))
    f = open(out, "a", encoding="utf-8", newline="")
    t0, n = time.time(), 0
    for r in rows:
        fn = r["file_name"]
        if fn in done:
            continue
        img = np.ascontiguousarray(np.array(Image.open(os.path.join(root, fn)).convert("RGB"))[:, :, ::-1])
        res = ocr.predict(img)[0]
        txt = order(list(res["rec_texts"]), res["rec_boxes"].tolist()) if len(res["rec_texts"]) else ""
        txt = " ".join(txt.replace("\t", " ").splitlines())
        f.write(fn + "\t" + txt + "\n")
        f.flush()
        n += 1
        if n % 100 == 0:
            print(n, round((time.time() - t0) / n, 2), "s/image", flush=True)
    print("done", n, "images", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
