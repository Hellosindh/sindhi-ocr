"""Read the Sindhi OCR Benchmark with Tesseract (command line, default settings: -l snd only) and the official
Sindhi model snd.traineddata from github.com/tesseract-ocr/tessdata. 8 images are read in parallel.

    python benchmark/run_tesseract.py <benchmark folder> <out.tsv> <tessdata folder> [tesseract executable]
"""
import csv
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

root, out, tessdata = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
exe = sys.argv[4] if len(sys.argv) > 4 else "tesseract"
rows = list(csv.DictReader(open(root / "metadata.csv", encoding="utf-8")))
env = dict(os.environ, OMP_THREAD_LIMIT="1")


def read(r):
    p = subprocess.run([exe, str(root / r["file_name"]), "stdout", "-l", "snd", "--tessdata-dir", tessdata],
                       capture_output=True, env=env)
    lines = [line.strip() for line in p.stdout.decode("utf-8", "replace").splitlines() if line.strip()]
    return r["file_name"], (chr(92) + "n").join(line.replace("\t", " ") for line in lines)


started = time.time()
with ThreadPoolExecutor(8) as pool:
    results = list(pool.map(read, rows))
with open(out, "w", encoding="utf-8") as f:
    for name, text in results:
        f.write(f"{name}\t{text}\n")
print(f"{len(rows)} images in {time.time() - started:.1f} s")
