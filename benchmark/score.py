"""Score OCR outputs against the Sindhi OCR Benchmark (hellosindh/Sindhi-OCR-Benchmark).

    python benchmark/score.py <benchmark folder> <outputs.tsv>

<benchmark folder> holds metadata.csv and images/ (a download of the Hugging Face dataset).
<outputs.tsv> has one line per image: file_name <TAB> text, with the lines of a page joined by a literal \\n.

Rules: Unicode NFC; the three heh forms (U+0647, U+06C1, U+06BE) count as one letter; spaces are collapsed;
the lines of a full page are joined with spaces. Everything else counts, including vowel marks and punctuation.
Errors (edit distance) are added up over each set and divided by the set's total characters (CER) or words
(WER). Overall accuracy = the mean of (100% - CER) over the four sets, so each set counts equally.
"""
import csv
import sys
import unicodedata
from pathlib import Path

TYPES = {"book_line": "Books", "newspaper_line": "Newspaper", "handwriting": "Handwriting", "full_page": "Full pages"}


def norm(text: str) -> str:
    text = unicodedata.normalize("NFC", text.replace("\\n", " ").replace("\n", " "))
    text = text.replace("ه", "ھ").replace("ہ", "ھ")
    return " ".join(text.split())


def dist(a, b) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def main() -> None:
    root, outs = Path(sys.argv[1]), Path(sys.argv[2])
    gold = list(csv.DictReader(open(root / "metadata.csv", encoding="utf-8")))
    got = {}
    for line in open(outs, encoding="utf-8"):
        if "\t" in line:
            key, value = line.rstrip("\n").split("\t", 1)
            got[key] = value
    missing = sum(g["file_name"] not in got for g in gold)
    sums = {}
    for g in gold:
        t, r = norm(g["text"]), norm(got.get(g["file_name"], ""))
        s = sums.setdefault(g["type"], [0, 0, 0, 0, 0])
        s[0] += dist(t, r)
        s[1] += len(t)
        s[2] += dist(t.split(), r.split())
        s[3] += len(t.split())
        s[4] += 1
    accuracies = []
    print(f"{'set':12s} {'items':>5s} {'CER':>8s} {'WER':>8s} {'accuracy':>9s}")
    for kind, name in TYPES.items():
        if kind in sums:
            c, n, w, nw, items = sums[kind]
            accuracies.append(100 - 100 * c / n)
            print(f"{name:12s} {items:5d} {100 * c / n:7.2f}% {100 * w / nw:7.2f}% {accuracies[-1]:8.2f}%")
    print(f"Overall accuracy (mean of the sets): {sum(accuracies) / len(accuracies):.2f}%")
    if missing:
        print(f"warning: {missing} images have no output (scored as empty)")


if __name__ == "__main__":
    main()
