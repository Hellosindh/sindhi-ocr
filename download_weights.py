"""Download the trained weights from this repository's GitHub release into model/weights/.

    python download_weights.py            # all weights (about 200 MB)
    python download_weights.py reader     # only what ocr_page.py needs: reader + line detector
"""
from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

REPO = "Hellosindh/sindhi-ocr"
TAG = "weights-v1"
FILES = {
    "ocr_v4.pt": "reader",              # line reader v4, 32 px (use this)
    "linedet.pt": "reader",             # line detector
    "ocr_48px.pt": "all",               # line reader at 48 px: more accurate, about 2x slower (run with OCR_HEIGHT=48)
    "ocr_v3.pt": "all",                 # line reader v3, the earlier fine-tune
    "ocr_v2.pt": "all",                 # line reader v2, base model on synthetic lines (start point for your own fine-tune)
    "layout.pt": "all",                 # page layout regions (books / documents)
    "layout_newspaper.pt": "all",       # newspaper page layout (python -m newspaper.analyze page.jpg)
    "table.pt": "all",                  # table rows / columns / header
}


def main() -> None:
    only_reader = "reader" in sys.argv[1:]
    out = Path(__file__).resolve().parent / "model" / "weights"
    out.mkdir(parents=True, exist_ok=True)
    for name, group in FILES.items():
        if only_reader and group != "reader":
            continue
        dst = out / name
        if dst.exists():
            print(f"have {name}")
            continue
        url = f"https://github.com/{REPO}/releases/download/{TAG}/{name}"
        print(f"downloading {name} ...", flush=True)
        tmp = dst.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(dst)
    print("weights in", out)


if __name__ == "__main__":
    main()
