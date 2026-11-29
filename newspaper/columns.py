"""Column grid of a newspaper page, horizontal rules, and stories built on the grid.

A page is a grid of equal columns (mostly 8, sometimes 6, 7 or 9) that holds from top to bottom.
    grid(lines, W, med)          -> (left, width, n): column k spans left + k*width .. left + (k+1)*width
                                   (k = 0 is the LEFT-most column; reading goes right to left)
    rules(gray, width)           -> thin horizontal lines that separate stories
    stories(boxes, grid, rules)  -> list of stories: each a list of the boxes it owns, headline first,
                                   then the parts column by column, right to left, top to bottom

A story starts at a headline (Headline / Inverted-headline). It owns, in each column its headline spans,
the blocks below it down to the next headline in that column or a rule across that column. A
sub-headline with a rule (or a big gap) right above it starts a story of its own (small stories).
"""
from __future__ import annotations

import cv2
import numpy as np

STARTS = ("Headline", "Inverted-headline")
PARTS = ("Sub-headline", "Text", "Picture", "Caption")
STOPS = ("Masthead", "Advertisement", "Public-notice", "Table", "Page-footer", "Date-line")


def grid(lines, W: int, med: float):
    """Fit equal columns to the edges of body text lines. -> (left, width, n) or None."""
    body = [l for l in lines if l[4] < 1.3 * med and l[2] - l[0] > 4 * med]
    if len(body) < 30:
        return None
    x0 = np.array([l[0] for l in body], float)
    x1 = np.array([l[2] for l in body], float)
    widths = x1 - x0
    # full-width lines of one column are the most common width (justified text)
    hist, edges = np.histogram(widths, bins=80, range=(4 * med, W / 3))
    k = int(hist.argmax())
    colw = (edges[k] + edges[k + 1]) / 2
    lo, hi = np.percentile(x0, 1), np.percentile(x1, 99)
    best = None
    for n in range(5, 11):
        span = hi - lo
        w0 = span / n
        if not (0.8 * colw < w0 < 1.6 * colw):
            continue
        for w in np.linspace(w0 * 0.97, w0 * 1.03, 13):
            for left in np.linspace(lo - 0.3 * w, lo + 0.3 * w, 25):
                b = left + w * np.arange(n + 1)
                d0 = np.min(np.abs(x0[:, None] - b[None, :]), 1)
                d1 = np.min(np.abs(x1[:, None] - b[None, :]), 1)
                tol = 0.06 * w
                hit = (d0 < tol).astype(float) + (d1 < tol).astype(float)
                # each line should fit inside one column (or span whole columns)
                score = hit.mean()
                if best is None or score > best[0]:
                    best = (score, float(left), float(w), n)
    if best is None or best[0] < 0.5:
        return None
    return best[1], best[2], best[3]


def cols_of(box, g):
    """Columns a box covers (more than 40% of a column's width), as (first, last) left-to-right."""
    left, w, n = g
    cs = [k for k in range(n) if min(box[2], left + (k + 1) * w) - max(box[0], left + k * w) > 0.4 * w]
    if not cs:
        c = int(np.clip(((box[0] + box[2]) / 2 - left) // w, 0, n - 1))
        return c, c
    return cs[0], cs[-1]


def rules(gray, colw: float):
    """Thin horizontal ink lines at least 0.7 column long with clean paper just above and below them
    (a text baseline has letters over it): [(x0, y, x1)]."""
    bw = (gray < 140).astype(np.uint8)
    L = max(10, int(0.7 * colw))
    hor = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((1, L), np.uint8))
    n, _l, st, _c = cv2.connectedComponentsWithStats(hor, connectivity=8)
    H = gray.shape[0]
    out = []
    for i in range(1, n):
        x, y, w, h, _a = st[i]
        if h > 4 or w < L:
            continue
        above = bw[max(0, y - 4):max(0, y - 1), x:x + w]
        below = bw[min(H, y + h + 1):min(H, y + h + 4), x:x + w]
        if (above.size and above.mean() > 0.12) or (below.size and below.mean() > 0.12):
            continue
        out.append((int(x), int(y + h // 2), int(x + w)))
    return out


def _rule_between(rs, x0, x1, ya, yb, colw):
    """Is there a rule across [x0, x1] between heights ya and yb?"""
    for rx0, ry, rx1 in rs:
        if ya - 2 <= ry <= yb + 2 and min(rx1, x1) - max(rx0, x0) > 0.5 * min(colw, x1 - x0):
            return True
    return False


def stories(boxes, g, rs, med: float):
    """boxes: [x0, y0, x1, y1, class] -> list of stories (lists of boxes, reading order)."""
    left, w, n = g
    items = [b for b in boxes if b[4] in STARTS + PARTS + STOPS]
    cols = {id(b): cols_of(b, g) for b in items}
    # small stories: a sub-headline with a rule or a big gap right above it starts a story
    starts = [b for b in items if b[4] in STARTS]
    for b in items:
        if b[4] != "Sub-headline":
            continue
        c0, c1 = cols[id(b)]
        above = [o for o in items if o is not b and o[3] <= b[1] + med and o[3] > b[1] - 12 * med
                 and cols[id(o)][0] <= c1 and cols[id(o)][1] >= c0]
        gap = b[1] - max((o[3] for o in above), default=-1e9)
        if not above or gap > 2.5 * med or _rule_between(rs, b[0], b[2], b[1] - 3 * med, b[1], w):
            starts.append(b)
    starts.sort(key=lambda b: (b[1], -b[2]))
    owner = {}
    for s in starts:
        owner[id(s)] = id(s)
    out = []
    for s in starts:
        c0, c1 = cols[id(s)]
        mine = []
        for c in range(c0, c1 + 1):
            cx0, cx1 = left + c * w, left + (c + 1) * w
            below = sorted([b for b in items if b is not s and b[1] >= s[1] + 0.3 * (s[3] - s[1])
                            and cols[id(b)][0] <= c <= cols[id(b)][1]], key=lambda b: b[1])
            y = s[3]
            for b in below:
                if b[4] in STOPS or (b in starts and b is not s) or _rule_between(rs, cx0, cx1, y - med, b[1], w):
                    break
                if id(b) in owner:
                    continue
                # a block wider than this story's columns belongs to something else
                bc0, bc1 = cols[id(b)]
                if bc0 < c0 or bc1 > c1:
                    break
                owner[id(b)] = id(s)
                mine.append((c, b))
                y = b[3]
        if mine or s[4] in STARTS:
            # reading order: headline, then columns right to left, each top to bottom
            parts = [b for _c, b in sorted(mine, key=lambda cb: (-cb[0], cb[1][1]))]
            seen, ordered = set(), []
            for b in parts:
                if id(b) not in seen:
                    seen.add(id(b)); ordered.append(b)
            out.append([s] + ordered)
    # blocks no headline reached: join the story just above in the same column (no rule between, small
    # gap), else start a headless story (continuations, briefs) with the blocks under it in that column
    orphans = sorted([b for b in items if b[4] in PARTS and id(b) not in owner], key=lambda b: b[1])
    by_id = {id(st[0]): st for st in out}
    for b in orphans:
        if id(b) in owner:
            continue
        c0, c1 = cols[id(b)]
        above = [o for o in items if id(o) in owner and o[3] <= b[1] + med and cols[id(o)][0] <= c1
                 and cols[id(o)][1] >= c0 and o[4] not in STOPS]
        if above:
            o = max(above, key=lambda o: o[3])
            st = by_id.get(owner[id(o)])
            if st is not None and b[1] - o[3] < 2.5 * med and not _rule_between(rs, b[0], b[2], o[3] - med, b[1], w):
                st.append(b); owner[id(b)] = owner[id(o)]
                continue
        st = [b]; owner[id(b)] = id(b); by_id[id(b)] = st; out.append(st)
    for st in out:  # keep reading order: first box, then right to left, top to bottom
        head, rest = st[0], st[1:]
        rest.sort(key=lambda b: (-cols[id(b)][1], b[1]))
        st[:] = [head] + rest
    return out


def outline(story, pad: float = 2.0):
    """Union of the story's boxes as a polygon (list of (x, y)), for drawing / export."""
    xs = sorted({v for b in story for v in (b[0] - pad, b[2] + pad)})
    ys = sorted({v for b in story for v in (b[1] - pad, b[3] + pad)})
    xi = {v: i for i, v in enumerate(xs)}
    yi = {v: i for i, v in enumerate(ys)}
    m = np.zeros((len(ys), len(xs)), np.uint8)
    for b in story:
        m[yi[b[1] - pad]:yi[b[3] + pad], xi[b[0] - pad]:xi[b[2] + pad]] = 1
    big = cv2.resize(m * 255, (len(xs) * 4, len(ys) * 4), interpolation=cv2.INTER_NEAREST)
    cnts, _h = cv2.findContours(big, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polys = []
    for c in cnts:
        pts = []
        for (px, py) in c[:, 0, :]:
            i, j = min(len(xs) - 1, px // 4), min(len(ys) - 1, py // 4)
            pts.append((xs[i], ys[j]))
        polys.append(pts)
    return polys
