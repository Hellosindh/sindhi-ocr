"""Line-detector maps as extra model input (newspaper layout v4).

For a page fitted to the 1024 x 704 canvas: an RGB picture where every text line box is painted with
    R = 255 (a text line is here), G = line height relative to the page's usual body line (64 = usual,
    128 = twice as tall, 255 = 4x or more), B = the detector's line type (body 50, heading 100,
    header 150, footer 200, footnote 250).
Headline vs body, column gutters and blocks are then plain to the network.

    render(lines, scale) -> (1024, 704, 3) uint8
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from newspaper.model import H_IN, W_IN  # noqa: E402

TYPES = {"body": 50, "heading": 100, "header": 150, "footer": 200, "footnote": 250}


def scale_of(w: int, h: int) -> float:
    s = H_IN / h
    return W_IN / w if round(w * s) > W_IN else s


def render(lines, scale: float) -> np.ndarray:
    out = np.zeros((H_IN, W_IN, 3), np.uint8)
    body = [l[4] for l in lines if l[5] == "body"] or [l[4] for l in lines] or [10]
    med = float(np.median(body))
    for x0, y0, x1, y1, hgt, typ in sorted(lines, key=lambda l: -l[4]):
        a, b, c, d = int(x0 * scale), int(y0 * scale), int(np.ceil(x1 * scale)), int(np.ceil(y1 * scale))
        if c <= a or d <= b:
            continue
        g = int(min(255, 64 * hgt / med))
        out[b:d, a:c] = (255, g, TYPES.get(typ, 50))
    return out
