"""Whole newspaper page analysis: the layout model's blocks + the column grid + stories in reading order.

    analyze(gray) -> {
        "size": [W, H], "columns": {"left", "width", "count"} or None,
        "masthead": box, "date_line": box,
        "stories": [{"blocks": [{"class", "box"}...] (reading order), "columns": [first, last], "outline": [[x, y]...]}],
        "adverts": [box], "notices": [box], "headers": [box], "footers": [box], "others": [{"class", "box"}],
        "ms": time taken }

Story order on the page: top to bottom, right to left (by each story's first block).

Run:  python -m newspaper.analyze <page image> [--json out.json] [--draw out.jpg]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from newspaper import columns as C  # noqa: E402

_det = None
COLORS = {"Masthead": (0, 200, 200), "Date-line": (0, 150, 150), "Headline": (220, 0, 0), "Inverted-headline": (255, 0, 160),
          "Sub-headline": (230, 130, 0), "Text": (60, 160, 60), "Picture": (0, 110, 230), "Caption": (120, 120, 255),
          "Advertisement": (150, 70, 0), "Public-notice": (110, 0, 170), "Table": (0, 0, 0), "Page-header": (150, 150, 150),
          "Page-footer": (150, 150, 150)}  # RGB


def detector():
    global _det
    if _det is None:
        from newspaper.model import Detector
        _det = Detector()
    return _det


def grid_from_blocks(blocks, W):
    """Column grid from text blocks (each one column wide): same fit as columns.grid, on block edges."""
    texts = [b for b in blocks if b[4] == "Text"]
    if len(texts) < 6:
        return None
    hs = sorted(b[3] - b[1] for b in texts)
    med = max(4.0, float(np.median([min(h, 40) for h in hs])) / 6)  # rough body line height
    fake = [[b[0], b[1], b[2], b[3], med, "body"] for b in texts for _ in range(3)]
    return C.grid(fake, W, med * 1.0), med


_ld = None


def page_lines(gray):
    """Line detector output as [x0, y0, x1, y1, height, type] (one pass, no row joining)."""
    global _ld
    from layout.news_lines import fast_lines
    if _ld is None:
        from linedet.detect import LineDetector
        _ld = LineDetector()
    side = min(2400, max(gray.shape))
    return [[*l["box"], l["height"], l["type"]] for l in fast_lines(_ld, gray, side)]


def analyze(gray: np.ndarray, lines=None) -> dict:
    t0 = time.time()
    H, W = gray.shape
    if lines is None:
        lines = page_lines(gray)
    regions, _stories = detector()(gray, lines)
    blocks = [[x0, y0, x1, y1, c] for x0, y0, x1, y1, c, _s in regions]
    res = {"size": [W, H], "columns": None, "masthead": None, "date_line": None, "stories": [],
           "adverts": [], "notices": [], "headers": [], "footers": [], "others": [],
           "regions": [{"class": c, "box": [round(x0), round(y0), round(x1), round(y1)], "score": round(sc, 2)}
                       for x0, y0, x1, y1, c, sc in regions]}
    for b in blocks:
        box = [round(v) for v in b[:4]]
        if b[4] == "Masthead":
            res["masthead"] = box
        elif b[4] == "Date-line":
            res["date_line"] = box
        elif b[4] == "Advertisement":
            res["adverts"].append(box)
        elif b[4] == "Public-notice":
            res["notices"].append(box)
        elif b[4] == "Page-header":
            res["headers"].append(box)
        elif b[4] == "Page-footer":
            res["footers"].append(box)
    body = [l[4] for l in lines if l[5] == "body"]
    med = float(np.median(body)) if body else 10.0
    g = C.grid(lines, W, med) if lines else None
    if g is None:
        got = grid_from_blocks(blocks, W)
        g = got[0] if got else None
    if g:
        res["columns"] = {"left": round(g[0], 1), "width": round(g[1], 1), "count": g[2]}
        rs = C.rules(gray, g[1])
        sts = C.stories(blocks, g, rs, med)
        used = set()
        for st in sts:
            cs = [C.cols_of(b, g) for b in st]
            res["stories"].append({
                "blocks": [{"class": b[4], "box": [round(v) for v in b[:4]]} for b in st],
                "columns": [min(c[0] for c in cs), max(c[1] for c in cs)],
                "outline": [[[round(x), round(y)] for x, y in poly] for poly in C.outline(st)]})
            used |= {id(b) for b in st}
        for b in blocks:
            if id(b) not in used and b[4] in C.PARTS + C.STARTS:
                res["others"].append({"class": b[4], "box": [round(v) for v in b[:4]]})
    else:
        res["others"] = [{"class": b[4], "box": [round(v) for v in b[:4]]} for b in blocks
                         if b[4] in C.PARTS + C.STARTS]
    res["stories"].sort(key=lambda s: (round(s["blocks"][0]["box"][1] / 40), -s["blocks"][0]["box"][2]))
    res["ms"] = round((time.time() - t0) * 1000)
    return res


def draw(gray, res):
    img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    H, W = gray.shape
    over = img.copy()
    rng = np.random.default_rng(3)
    for st in res["stories"]:
        col = tuple(int(v) for v in rng.integers(40, 230, 3))
        m = np.zeros((H, W), np.uint8)
        for b in st["blocks"]:
            x0, y0, x1, y1 = b["box"]
            cv2.rectangle(m, (x0, y0), (x1, y1), 255, -1)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        over[m > 0] = (0.55 * over[m > 0] + 0.45 * np.array(col)).astype(np.uint8)
        cnts, _h = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(over, cnts, -1, col, 2)
    for name, key in (("Masthead", "masthead"), ("Date-line", "date_line")):
        if res[key]:
            x0, y0, x1, y1 = map(int, res[key]["box"] if isinstance(res[key], dict) else res[key])
            cv2.rectangle(over, (x0, y0), (x1, y1), COLORS[name][::-1], 3)
    for name, key in (("Advertisement", "adverts"), ("Public-notice", "notices"), ("Page-header", "headers"),
                      ("Page-footer", "footers")):
        for b in res[key]:
            x0, y0, x1, y1 = map(int, b["box"] if isinstance(b, dict) else b)
            cv2.rectangle(over, (x0, y0), (x1, y1), COLORS[name][::-1], 3)
            cv2.putText(over, name[:6], (x0 + 3, y0 + 16), 0, 0.5, COLORS[name][::-1], 2)
    c = res["columns"]
    if c:
        for k in range(c["count"] + 1):
            x = int(c["left"] + k * c["width"])
            cv2.line(over, (x, 0), (x, H), (0, 0, 255), 1)
    return over


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("page")
    ap.add_argument("--json")
    ap.add_argument("--draw")
    a = ap.parse_args()
    gray = cv2.imread(a.page, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise SystemExit(f"cannot read {a.page}")
    s = 2400 / max(gray.shape)  # pages are analysed at most 2400 px on the long side
    if s < 1:
        gray = cv2.resize(gray, (round(gray.shape[1] * s), round(gray.shape[0] * s)), interpolation=cv2.INTER_AREA)
    lines = page_lines(gray)
    res = analyze(gray, lines)
    res = analyze(gray, lines)  # second run: timing without model loading
    print(f"{res['ms']} ms, columns {res['columns']}, stories {len(res['stories'])}, adverts {len(res['adverts'])}, "
          f"notices {len(res['notices'])}")
    if a.json:
        Path(a.json).write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    if a.draw:
        cv2.imwrite(a.draw, draw(gray, res))


if __name__ == "__main__":
    main()
