"""Read the Sindhi OCR Benchmark with the AMBILE "MB Hamiz Ali Sindhi OCR" engine: its own libtesseract410.dll
and snd.traineddata, called through Tesseract's C API (same reading as the program; page segmentation mode
3 = fully automatic, the program's default). Usage: python benchmark/run_ambile.py <dataset folder> <out.tsv> [psm]"""
import csv
import ctypes
import os
import sys
import time
from pathlib import Path

APP = Path(os.environ.get("AMBILE_DIR", r"C:\Program Files (x86)\AMBILE Hamiz Ali Sindhi OCR"))  # install folder
os.add_dll_directory(str(APP / "x64"))
lept = ctypes.CDLL(str(APP / "x64" / "liblept1780.dll"))
tess = ctypes.CDLL(str(APP / "x64" / "libtesseract410.dll"))
tess.TessVersion.restype = ctypes.c_char_p
tess.TessBaseAPICreate.restype = ctypes.c_void_p
tess.TessBaseAPIInit3.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p]
tess.TessBaseAPISetPageSegMode.argtypes = [ctypes.c_void_p, ctypes.c_int]
tess.TessBaseAPISetImage2.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
tess.TessBaseAPIGetUTF8Text.argtypes = [ctypes.c_void_p]
tess.TessBaseAPIGetUTF8Text.restype = ctypes.c_void_p
tess.TessDeleteText.argtypes = [ctypes.c_void_p]
tess.TessBaseAPIClear.argtypes = [ctypes.c_void_p]
lept.pixRead.argtypes = [ctypes.c_char_p]
lept.pixRead.restype = ctypes.c_void_p
lept.pixDestroy.argtypes = [ctypes.POINTER(ctypes.c_void_p)]


def main():
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    psm = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    print("tesseract", tess.TessVersion().decode())
    api = tess.TessBaseAPICreate()
    assert tess.TessBaseAPIInit3(api, str(APP / "tessdata").encode(), b"snd") == 0, "init failed"
    tess.TessBaseAPISetPageSegMode(api, psm)
    rows = list(csv.DictReader(open(root / "metadata.csv", encoding="utf-8")))
    t0 = time.time()
    with open(out, "w", encoding="utf-8") as f:
        for r in rows:
            pix = ctypes.c_void_p(lept.pixRead(str(root / r["file_name"]).encode("mbcs")))
            assert pix.value, r["file_name"]
            tess.TessBaseAPISetImage2(api, pix)
            p = tess.TessBaseAPIGetUTF8Text(api)
            text = ctypes.string_at(p).decode("utf-8", "replace") if p else ""
            tess.TessDeleteText(p)
            tess.TessBaseAPIClear(api)
            lept.pixDestroy(ctypes.byref(pix))
            lines = [l.strip() for l in text.splitlines() if l.strip()]
            f.write(r["file_name"] + "\t" + "\\n".join(l.replace("\t", " ") for l in lines) + "\n")
    print(f"{len(rows)} images in {time.time() - t0:.1f} s (psm {psm})")


if __name__ == "__main__":
    main()
