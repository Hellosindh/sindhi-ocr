"""Newspaper layout network: the book layout U-Net (layout.model.LayoutNet) with newspaper classes and a
second output layer for whole stories.

Output at 1/4 resolution:
    0 .. N              class logits per pixel (0 = background), painted on each region's core
    N+1 .. N+4          distances to the region's left, top, right, bottom edge (fraction of the input height)
    N+5, N+6            story / no-story logits (a story holds other regions, so it has its own layer)
    N+7 .. N+10         distances to the story's edges

Pages go in as gray, H x W = 1024 x 704 (height 1024, width scaled, padded right with paper).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from layout.model import LayoutNet, merge_duplicates, net_input  # noqa: E402,F401
from linedet.model import conv  # noqa: E402

CLASSES = ["Masthead", "Date-line", "Headline", "Inverted-headline", "Sub-headline", "Text", "Picture", "Caption",
           "Advertisement", "Public-notice", "Table", "Page-header", "Page-footer"]

N = len(CLASSES)
STRIDE = 4
H_IN, W_IN = 1024, 704
WEIGHTS = ROOT / "model" / "weights" / "layout_newspaper.pt"


class NewsNet(LayoutNet):
    """extra = 3: the line-detector maps (newspaper.linemaps) come in as three more input channels (v4)."""

    def __init__(self, width: int = 32, extra: int = 0):
        super().__init__(width)
        self.extra = extra
        if extra:
            self.stem[0] = conv(3 + extra, width, 2)
        c1 = width * 2
        self.n_classes = N
        self.cls = nn.Sequential(conv(c1, c1), nn.Conv2d(c1, N + 1, 1))
        self.story = nn.Sequential(conv(c1, c1), nn.Conv2d(c1, 2 + 4, 1))

    def forward(self, x):
        s0 = self.stem(x)
        s1 = self.d1(s0)
        s2 = self.d2(s1)
        s3 = self.d3(s2)
        s4 = self.d4(s3)
        s5 = self.d5(s4)
        y = self.u4(s5, s4)
        y = self.u3(y, s3)
        y = self.u2(y, s2)
        y = self.u1(y, s1)
        st = self.story(y)
        return torch.cat([self.cls(y), F.softplus(self.box(y)), st[:, :2], F.softplus(st[:, 2:])], 1)


def _boxes(prob_fg, edges, side, min_score, min_cells, cls_id):
    from scipy import ndimage
    out = []
    comps, n = ndimage.label(prob_fg > min_score)
    for idx in range(1, n + 1):
        ys, xs = np.nonzero(comps == idx)
        if len(ys) < min_cells:
            continue
        w = prob_fg[ys, xs]
        cx, cy = (xs + 0.5) * STRIDE, (ys + 0.5) * STRIDE
        x0 = float(np.average(cx - edges[0, ys, xs], weights=w))
        y0 = float(np.average(cy - edges[1, ys, xs], weights=w))
        x1 = float(np.average(cx + edges[2, ys, xs], weights=w))
        y1 = float(np.average(cy + edges[3, ys, xs], weights=w))
        out.append((max(0.0, x0), max(0.0, y0), x1, y1, cls_id, float(w.mean())))
    return out


def decode(out: torch.Tensor, min_score: float = 0.4, min_cells: int = 2):
    """-> per image (regions [(x0,y0,x1,y1,class,score)], stories [(x0,y0,x1,y1,-1,score)]) in input pixels."""
    res = []
    prob = out[:, : N + 1].float().softmax(1).cpu().numpy()
    edges = out[:, N + 1: N + 5].float().cpu().numpy() * H_IN
    sprob = out[:, N + 5: N + 7].float().softmax(1)[:, 1].cpu().numpy()
    sedges = out[:, N + 7: N + 11].float().cpu().numpy() * H_IN
    for b in range(out.shape[0]):
        label = prob[b].argmax(0)
        boxes = []
        for k in range(1, N + 1):
            pk = np.where(label == k, prob[b, k], 0.0)
            boxes += _boxes(pk, edges[b], H_IN, min_score, min_cells, k - 1)
        stories = _boxes(sprob[b], sedges[b], H_IN, 0.5, 6, -1)
        res.append((merge_duplicates(boxes), merge_duplicates(stories)))
    return res


def fit(gray: np.ndarray) -> tuple[np.ndarray, float]:
    """Page -> 1024 x 704 network canvas (height 1024, paper padding), and the scale used."""
    import cv2
    h, w = gray.shape
    s = H_IN / h
    nw = min(W_IN, round(w * s))
    if round(w * s) > W_IN:  # very wide page: fit the width instead
        s = W_IN / w
    small = cv2.resize(gray, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    canvas = np.full((H_IN, W_IN), 255, np.uint8)
    canvas[: small.shape[0], : small.shape[1]] = small
    return canvas, s


def model_input(gray_canvas: torch.Tensor, lines_canvas: torch.Tensor | None) -> torch.Tensor:
    """(B,1,H,W) gray 0..255 [+ (B,3,H,W) line maps 0..255] -> network input."""
    x = net_input(gray_canvas)
    if lines_canvas is not None:
        x = torch.cat([x, lines_canvas.float() / 255.0], 1)
    return x


class Detector:
    """Run the trained model on a page: boxes in the page's own pixels. Line-map models (v4) need the
    page's line-detector lines ([x0, y0, x1, y1, height, type] in page pixels)."""

    def __init__(self, weights: Path = WEIGHTS, device: str | None = None):
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        ck = torch.load(weights, map_location="cpu", weights_only=False)
        self.extra = ck.get("extra", 0)
        self.m = NewsNet(extra=self.extra).eval().to(self.dev)
        self.m.load_state_dict(ck["state"])

    @torch.no_grad()
    def __call__(self, gray: np.ndarray, lines=None):
        canvas, s = fit(gray)
        maps = None
        if self.extra:
            from newspaper.linemaps import render
            if lines is None:
                from newspaper.analyze import page_lines
                lines = page_lines(gray)
            maps = torch.from_numpy(render(lines, s)).permute(2, 0, 1)[None].to(self.dev)
        x = model_input(torch.from_numpy(canvas)[None, None].to(self.dev), maps)
        regions, stories = decode(self.m(x))[0]
        f = 1.0 / s
        return ([(x0 * f, y0 * f, x1 * f, y1 * f, CLASSES[c], sc) for x0, y0, x1, y1, c, sc in regions],
                [(x0 * f, y0 * f, x1 * f, y1 * f, sc) for x0, y0, x1, y1, _c, sc in stories])
