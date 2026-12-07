# Benchmark

How Sindhi OCR compares with other Sindhi OCR systems, and the scripts we used to measure it.

The test data is the [Sindhi OCR Benchmark](https://huggingface.co/datasets/hellosindh/Sindhi-OCR-Benchmark)
on Hugging Face: 2,696 images with checked transcripts, none of them used in training.

| Set | Items | What it is |
|---|---:|---|
| Books | 1,413 | Single text lines cut from 15 Sindhi books |
| Newspaper | 196 | Lines and headlines cut from Sindhi newspapers |
| Handwriting | 1,060 | Handwritten Sindhi sentences and words, one line per image |
| Full pages | 27 | Whole pages: phone photos and scans of Sindhi books |

## Results

All systems were run on the same laptop CPU, one after another, on 2026-12-07, on every image of the benchmark.

| OCR system | Books CER | Books WER | Newspaper CER | Newspaper WER | Handwriting CER | Handwriting WER | Full pages CER | Full pages WER | **Mean accuracy** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Sindhi OCR** (48 px reader) ¹ | **7.91%** | **21.19%** | **20.40%** | **40.20%** | **33.26%** | **66.60%** | **19.01%** | **31.58%** | **79.85%** |
| [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) 3.8 (`sd`) ² | 28.43% | 72.19% | 49.10% | 85.05% | 38.97% | 85.90% | 36.38% | 71.06% | **61.78%** |
| [AMBILE Hamiz Ali OCR](https://ambile.pk/ambile-hamiz-ali-sindhi-ocr.html) 4.7.1 ³ | 36.01% | 69.50% | 59.06% | 76.33% | 80.46% | 111.07% | 32.75% | 53.02% | **47.93%** |
| [Tesseract](https://github.com/tesseract-ocr/tesseract) 5.4 (Sindhi) ⁴ | 48.05% | 73.53% | 51.47% | 71.23% | 87.70% | 103.81% | 37.69% | 56.17% | **43.77%** |

CER = character error rate, WER = word error rate; lower is better. **Mean accuracy** = the average of
100% − CER over Books, Newspaper, Handwriting and Full pages, so every set counts equally whatever its size.
WER can be above 100% when a system outputs more wrong words than the transcript has.

¹ The Windows app's page pipeline (layout, line detection, then the 48 px reader `ocr_48px.pt`) with automatic
word correction turned off. Every image goes through the full page pipeline, also the single-line images.
3,335 s for all 2,696 images, about 1.2 s per image. This repository's Python pipeline
(`run_sindhi_ocr.py`, below) uses the same models but is not the app's engine, so its numbers can differ a
little.

² PaddleOCR 3.8.0 with PaddlePaddle 3.3.1 (CPU), `lang="sd"`, which loads its Arabic-script models
(PP-OCRv5_server_det for text detection, arabic_PP-OCRv5_mobile_rec for reading). Document orientation, page
unwarping and text-line orientation were turned off, because with them on it rotated single-line images and
read nothing useful; oneDNN was turned off because of a Windows error. Detected text boxes are put into lines
top to bottom and each line right to left. Its reader outputs Arabic letter forms for several Sindhi letters
(for example ك for ڪ), which count as errors. 11,714 s, about 4.3 s per image.

³ AMBILE Hamiz Ali Sindhi OCR 4.7.1 with its default settings (automatic page layout, default engine), exactly
as it runs after installing: its own Tesseract 4.1.0 library and Sindhi model, called directly. It has no
automatic spell check (its spell checker only underlines words). 493 s, about 0.18 s per image.

⁴ Official Windows build 5.4.0 with the official Sindhi model (`snd.traineddata` from
[tesseract-ocr/tessdata](https://github.com/tesseract-ocr/tessdata)), default settings (`-l snd`). 58 s with
8 images in parallel. The Sindhi Language Authority's online OCR (sindhiocr.com) could not be tested: every
upload failed on its server, and the site points to gImageReader with this Tesseract Sindhi model instead.

## How it is scored

Each output is compared with the transcript character by character (CER) and word by word (WER). These
differences are **not** counted as mistakes:

- the three heh forms (ه، ہ، ھ) written for one another
- extra spaces
- where a full page's lines break (each page's lines are joined with spaces before comparing)

Everything else counts, including vowel marks and punctuation. Text is compared in Unicode NFC. Errors are
added up over each whole set, then divided by its total characters (or words).

All results are **raw output, with no spell check** or language model, because that measures the reading
itself.

## Run it yourself

1. Download the benchmark:

   ```bash
   pip install huggingface_hub
   huggingface-cli download hellosindh/Sindhi-OCR-Benchmark --repo-type dataset --local-dir Sindhi-OCR-Benchmark
   ```

2. Read every image with one OCR system. Each script writes a TSV file with one line per image
   (`file_name`, a tab, then the text with the page's lines joined by a literal `\n`):

   | Script | System |
   |---|---|
   | `run_sindhi_ocr.py` | Sindhi OCR, this repository's page pipeline (`python download_weights.py` first) |
   | `run_paddle.py` | PaddleOCR 3.x (`pip install paddleocr paddlepaddle`) |
   | `run_ambile.py` | AMBILE Hamiz Ali Sindhi OCR (Windows, installed; set `AMBILE_DIR` if it is not in the default folder) |
   | `run_tesseract.py` | Tesseract with the official Sindhi model |

   ```bash
   OCR_HEIGHT=48 python benchmark/run_sindhi_ocr.py Sindhi-OCR-Benchmark sindhi_ocr.tsv --weights model/weights/ocr_48px.pt
   python benchmark/run_paddle.py Sindhi-OCR-Benchmark paddle.tsv
   python benchmark/run_ambile.py Sindhi-OCR-Benchmark ambile.tsv
   python benchmark/run_tesseract.py Sindhi-OCR-Benchmark tesseract.tsv path/to/tessdata
   ```

3. Score it:

   ```bash
   python benchmark/score.py Sindhi-OCR-Benchmark sindhi_ocr.tsv
   ```

   It prints CER, WER and accuracy for each set and the mean accuracy.

To test your own OCR, write its output in the same TSV format and run `score.py` on it.
