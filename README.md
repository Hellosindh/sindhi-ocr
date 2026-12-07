# Sindhi OCR

Free Sindhi OCR by [Hello Sindh](https://hellosindh.com): turn pictures, scans and PDFs of Sindhi books into editable Sindhi text, on your own computer.

<p>
  <a href="https://github.com/Hellosindh/sindhi-ocr/releases/latest/download/SindhiOCR-Setup.exe"><img alt="Download for Windows" src="https://img.shields.io/badge/Download-Windows%2010%20%2F%2011-0078D4?style=for-the-badge&logo=windows&logoColor=white" height="40"></a>
  &nbsp;
  <a href="https://play.google.com/store/apps/details?id=com.hellosindh.sindhiocr"><img alt="Get it on Google Play" src="https://img.shields.io/badge/Android-Google%20Play-3DDC84?style=for-the-badge&logo=android&logoColor=white" height="40"></a>
</p>

---

# Open-source models

This repository holds the models and code behind the app, for reading printed **Sindhi** (Arabic
script) from scans and photos: a line reader, a line detector, a page-layout model and a table model, with
the scripts that made their training data and trained them. All of it was designed and trained by Hello
Sindh and is released under the **MIT License**, code and weights alike, so you can use it, change it and
fine-tune it for your own books, newspapers or forms. The weights are in the release
[Model weights v1](https://github.com/Hellosindh/sindhi-ocr/releases/tag/weights-v1).

---

## The models

| File | What it does | Architecture | Size |
|---|---|---|---|
| `ocr_v4.pt` | **Line reader v4** (use this one): one text line image in, text out | CNN + 2-layer BiLSTM + CTC, input height 32 px | 8.8 M params |
| `ocr_48px.pt` | **Line reader at 48 px**: more accurate on newspapers, photos, handwriting, numbers and coloured text, about 2x slower; run with `OCR_HEIGHT=48` | same network, input height 48 px | 8.8 M |
| `ocr_v3.pt` | Line reader v3: the earlier fine-tune, kept for comparison | same, 32 px | 8.8 M |
| `ocr_v2.pt` | Line reader v2, **base model**: trained only on synthetic lines; the start point of the fine-tune | same, 32 px | 8.8 M |
| `linedet.pt` | **Line detector**: finds every text line on a page and its type (body, heading, header, footer, footnote) | small U-Net, gray page + x/y coordinate channels, 1/2-resolution maps | 8.3 M |
| `layout.pt` | **Page layout**: regions (Text, Title, Section-header, Picture, Table, Caption, Footnote, List-item, Page-header, Page-footer, Formula, Contents-entry) | U-Net, page letterboxed to 640 px, per-pixel class + distance to the region's four edges | 8.4 M |
| `layout_newspaper.pt` | **Newspaper layout**: Masthead, Date-line, Headline, Inverted-headline (white on black bars), Sub-headline, Text, Picture, Caption, Advertisement, Public-notice, Table, Page-header, Page-footer | same U-Net, page fitted to 1024 x 704, gray page + 3 line-detector map channels | 8.4 M |
| `table.pt` | **Table structure**: row gaps, column gaps and header rows of a cropped table | same U-Net body, 3 outputs | 8.3 M |

The reader's character set (267 classes: Sindhi, Urdu and English letters, vowel marks, Sindhi / Arabic /
Latin digits, punctuation) is in [`character_dictionary.txt`](character_dictionary.txt). Index 0 is the
CTC blank.

All models are small on purpose: they run on an ordinary laptop CPU, and on a phone after ONNX export
(`model/export_android.py`).

## Test results

**Compared with other Sindhi OCR systems** on all 2,696 images of the benchmark (mean accuracy over books,
newspapers, handwriting and full pages): Sindhi OCR **79.85%**, PaddleOCR 61.78%, AMBILE Hamiz Ali OCR 47.93%,
Tesseract 43.77%. Full results, how they were scored and the scripts are in [`benchmark/`](benchmark/).

The reader alone:

Results were measured on the [Sindhi OCR Benchmark](https://huggingface.co/datasets/hellosindh/Sindhi-OCR-Benchmark),
with character error rate (CER) and word error rate (WER). Greedy decoding, no language model, no word
fixer: only the reader (and for whole pages, the line detector) is measured. Vowel marks count.

| Test set | `ocr_v4.pt` (32 px) | `ocr_48px.pt` (48 px) |
|---|---:|---:|
| 380 book lines | **2.91% CER**, 10.78% WER | 3.14% CER, 11.38% WER |
| 196 newspaper lines | 17.92% CER, 45.6% WER | **14.07% CER**, 38.7% WER |
| 27 pages (photos and scans) | 15.26% CER, 24.7% WER | **12.57% CER**, 20.4% WER |
| 1,060 handwriting lines | 21.58% CER, 60.2% WER | **18.12% CER**, 53.5% WER |

Speed on a laptop CPU (4 threads): `ocr_v4.pt` reads a line in about 38 ms, `ocr_48px.pt` in about 84 ms.

Where the reader still struggles (useful if you fine-tune): white-on-black headline bars, land-record
number tables like `145/10, (00_20)`, small Urdu text in Nastaliq ad fonts, and *pesh* / *shad*
(the reader prints about 83% of zabar and zer marks, 61% of pesh, almost no shad: most training labels
leave marks out).

Layout (box AP at IoU 0.5, mean over classes):

| Model | DocLayNet (documents) | Synthetic Sindhi pages | Sindhi newspaper pages |
|---|---|---|---|
| `layout.pt` | 0.42 | 0.64 | 0.05 |

Newspaper layout (`layout_newspaper.pt`), box AP at IoU 0.5 on 12 newspaper
pages: mean 0.39; Inverted-headline 0.82, Masthead 0.82, Headline 0.70, Date-line 0.64,
Picture 0.53. Adverts and public notices are still weak (0.08 / 0.03). About 70 ms per page on a laptop GPU.

Table model: rows exactly right on 82% (PubTables-1M) / 80% (synthetic Sindhi tables) of tables, columns on
97% / 99.75%.

Speed, measured on a laptop: a 16-line book photo takes about 1.0 s to straighten, 1.9 s to find lines and
0.7 s to read on a laptop CPU; with an RTX 3050 laptop GPU the layout model takes about
35 ms per page.

## Quick start

Python 3.10 or newer.

```bash
git clone https://github.com/Hellosindh/sindhi-ocr.git
cd sindhi-ocr
pip install -r requirements.txt          # install torch first from pytorch.org if you want CUDA
python download_weights.py               # all weights, about 270 MB  (or: python download_weights.py reader)
python ocr_page.py page.jpg              # prints the page text and the time of each step
python ocr_page.py *.jpg --out text/     # also writes text/<name>.txt
```

The 48 px reader reads lines at height 48, so set `OCR_HEIGHT=48` for it (the scripts stop with a message if
the height and the weights do not match):

```bash
OCR_HEIGHT=48 python ocr_page.py page.jpg --weights model/weights/ocr_48px.pt
```

Read single line images from your own code:

```python
import torch
from PIL import Image
from model.charset import Charset
from model.crnn import CRNN
from model.decode import greedy
from model.order import to_logical
from model.overfit import to_tensor

cs = Charset()
ck = torch.load("model/weights/ocr_v4.pt", map_location="cpu", weights_only=False)
reader = CRNN(ck["classes"]).eval()
reader.load_state_dict(ck["state"])

x = to_tensor(Image.open("line.png").convert("L")).unsqueeze(0)   # (1, 1, 32, W), ink high (48 with OCR_HEIGHT=48)
with torch.no_grad():
    text = to_logical(greedy(reader(x)[0].log_softmax(-1), cs), cs)  # visual -> logical (typing) order
print(text)
```

Score readers on your own labelled lines (before and after a fine-tune):

```bash
python evaluate.py --lines my_test/lines --labels my_test/labels.tsv \
       --weights model/weights/ocr_v4.pt model/weights/ocr_v3.pt
```

Draw the layout model's regions on pages: `python -m layout.demo pages/ --layout model/weights/layout.pt`.

Newspaper pages: `python -m newspaper.analyze page.jpg --draw out.jpg --json out.json` finds the regions,
the column grid (most papers have 6 to 9 equal columns) and the stories in reading order (top to bottom,
right to left): each headline owns the blocks below it in its columns, down to the next headline, a rule
or an advert.

## How a page is read

1. **Straighten** (`layout/orient.py`): tilt, sideways and upside-down pages are found from the ink's row
   profile; the reader breaks ties by how confidently it reads a few lines.
2. **(Optional) unwarp** a curled photo with a separate model, see [Unwarping](#unwarping-curled-pages).
3. **Find lines** (`linedet/detect.py`): the detector paints a thin core band through every line plus the
   line's height and type; each band becomes a line box. Small print is re-read at a larger scale.
4. **Reading order** (`reading_order`): header lines, then columns right to left (XY cut), footnotes,
   footer.
5. **Layout and tables** (optional, `layout/`): region boxes tag lines as headings, captions, tables;
   tables are split into rows and columns by `table.pt`.
6. **Read each line** (`model/crnn.py`): the crop gets an 8 px white border, is scaled to height 32 (48 for
   `ocr_48px.pt`) and read with greedy CTC; the reader outputs visual order, `model/order.py` turns it into logical order.

## Fine-tuning the line reader

### Your data

One folder per source, each with:

```
my_lines/
  lines/0001.png  0002.png ...
  transcripts.tsv            # filename<TAB>text, one line per image, text in logical (typing) order
```

Before training, clean the labels; these rules removed most of the bad labels in our data:

- drop lines marked unsure (`[UNCLEAR]`, `??`), empty labels, labels without any Arabic-script letter;
- write Sindhi yeh `ي` (U+064A), not Persian yeh `ی` (U+06CC);
- in Sindhi text, `۾` is often mistyped as `پر` (they look alike in many fonts) and `ڪ` as `ک`; check them;
- **compare every label with what the current reader sees** and drop the line when they differ by more than
  30% CER (`python -m model.check_lines my_lines` writes `my_lines/check.tsv` with the CER of every
  line). Such lines almost always have the wrong label or a bad crop;
- never train on lines from the books or newspaper issues you test on.

Heh forms (ھ / ه / ہ) are written in many ways by different typists; labels and reads are made canonical
by `model/heh_normalize.py` (rules in `model/heh_rules.md`) before training and scoring.

### The recipe we used

`model/train_finetune.py` made `ocr_v3.pt` from `ocr_v2.pt` (it writes `ocr_finetuned.pt`). Point its folder
constants at your data (real lines in `assets/training_data/<language>/`, test lines from books you never train
on in `assets/test_books/`) and run `python -m model.train_finetune --epochs 20 --patience 3`.

**Training mix**: 423,366 line images, drawn so that each kind takes this share of every epoch:

| Kind | Lines | Share |
|---|---|---|
| Real Sindhi lines (books, newspaper lines, hand-checked lines) | 216,822 | 51.2% |
| Real English lines | 19,977 | 4.7% |
| Real Urdu lines | 10,476 | 2.5% |
| Synthetic, clean (`make_synth.py`, `model/generate_500k.py`) | 63,580 | 15.0% |
| Synthetic, blurred | 31,790 | 7.5% |
| Synthetic, noisy | 31,790 | 7.5% |
| Synthetic coloured backgrounds: posters, banners, photos (`model/generate_color.py`) | 29,431 | 7.0% |
| Synthetic numbers: dates, money, phone numbers in 3 digit sets (`model/generate_numbers.py`) | 19,500 | 4.6% |

So about **58% real and 42% synthetic**, with the plain synthetic lines (the base model's own training
data) held at **30%**. English was kept near 5% on purpose so the reader stays a Sindhi reader.

**Settings**: Adam, learning rate 3e-5 with a one-cycle schedule (5% warm-up, then down), batch 16 with
lines of similar width batched together, lines up to 1600 px wide, up to 20 epochs, early stop after 3
epochs without improvement. The best step came at epoch 16 (step 416,000); one epoch over the mix took
about 1 h on an RTX 3050 laptop GPU (around 110 lines/s).

### Continue from the fine-tune, or start again from v2?

- **New data, same model shape** (more books, a new newspaper, new fonts): continue from
  `ocr_v4.pt`, train on **all** the data mixed together (old + new, real + synthetic, in the
  shares above), and restart the learning-rate schedule (short warm-up, then decay). It already knows what
  v2 knows; starting over from v2 costs many hours and usually ends at the same place.
- **Never train on the new data alone**: that is what makes a model forget.
- **Start from v2 (or from scratch)** only when the model itself changes: new characters in the character
  set, or a different network. A new input height does not need a restart: the network keeps the strongest
  of the CNN's output rows, so 32 px weights load unchanged at 48 px (see below).
- When unsure, run both starts for a few hours on the same mix and keep the one that scores better on your
  test lines.

## Avoiding catastrophic forgetting

Catastrophic forgetting is a fine-tuned model getting worse at what it could do before (other fonts, clean
synthetic text, numbers) while it learns your new data. The training script guards against it in four ways:

1. **Mix old data into every batch.** The base model's own kind of data (plain synthetic lines) stays at
   30% of the mix. With 20% we saw the forgetting check creep past its limit; at 30% it held. Coloured
   lines (7%) and number lines (4.6%) keep those skills alive too.
2. **A held-out forgetting check.** 1,000 synthetic lines that are never trained on (500 clean, 250 blurred,
   250 noisy, all fonts) are read at every evaluation.
3. **A hard limit on forgetting.** A step may only be saved if its CER on that check is no more than
   **1 CER point** (absolute, `FORGET_MARGIN = 0.01`) worse than the starting model's. A tighter guard blocked real gains on books;
   1 point let them through without visible damage.
4. **Save only real improvements.** The score is the mean CER of the book test's "select" half and 500
   held-out real lines; a step is written only when it beats both the base model and the fine-tune already
   on disk. The other half of the book test ("report") is only looked at, never used to choose, so the
   reported number is honest.

Also kept out of training: 500 number lines and 500 coloured lines (quick checks of those skills).

The published weights are never overwritten: the script refuses to write `ocr_v2.pt`, `ocr_v3.pt`, `ocr_v4.pt`
or `ocr_48px.pt`.

### How v4 and the 48 px reader were made

- **v4**: v3 was trained further on the training mix (a top-up run), then the weights were averaged:
  60% of that run and 40% of v3. The average kept v3's strengths and the new run's gains.
- **48 px**: continued from v4 with `OCR_HEIGHT=48` (`model/train_finetune.py` reads the same variable), on the
  same mix. At 48 px the CNN gives 2 rows instead of 1; `model/crnn.py` keeps the strongest of them, so no
  layer had to change. 2 epochs, about 4.5 h on an RTX 3050 laptop GPU (about 74 lines/s). Taller lines keep
  dots and vowel marks that are lost at 32 px; that is where the gains come from.

## Fine-tuning the layout model

```bash
python -m layout.train --sets doclaynet,sindhi_synth,my_pages --init model/weights/layout.pt \
       --out model/weights/layout_mine.pt --epochs 5 --lr 1e-3
```

- Each set is a folder `assets/layout_data/<set>/{train,test}/` with images and a `labels.jsonl`
  (`{"image": ..., "w": ..., "h": ..., "boxes": [[x0, y0, x1, y1, class_id], ...]}`).
- **Every set gets an equal share of each epoch**, whatever its size, so old sets keep their weight
  (this is the forgetting guard here), and every set's test split is scored after each epoch.
- `--init` starts from earlier weights; when you add classes (append them to `CLASSES` in
  `layout/model.py`), the old classes keep their trained head rows. Old 12-class weights still load.
- The best epoch is saved by the mean AP over all sets, so a gain on your pages cannot hide a loss on the
  others.
- Newspaper labels were made automatically from the line detector's output
  (`layout/news_lines.py`, `layout/news_labels.py`, `layout/news_dataset.py`): stacked body lines become
  Text blocks, tall lines headlines, large text-free ink areas pictures, a giant line at the top of page 1
  the masthead. Hold out whole issues for testing.

## Training the line detector and table model

- **Line detector**: `python -m linedet.synth_pages --count 5000` draws synthetic book, newspaper and
  magazine pages with exact line boxes; `python -m linedet.train --steps 30000` trains on random 512 px
  tiles (pages scaled to 1100-2300 px on the long side). The published detector was trained only on
  synthetic pages.
- **Table model**: `python -m layout.tables --epochs 8`, on PubTables-1M plus synthetic Sindhi tables
  (`python -m layout.synth_tables`).

## Making synthetic data

All generators render real Sindhi text with HarfBuzz shaping (correct joining, marks and kashida) in any
TrueType font. Put your fonts in `Fonts/`.

| Script | Lines it makes |
|---|---|
| `make_synth.py`, `model/generate_500k.py` | plain lines, clean / blurred / noisy, from a text corpus (`sindhi_corpus.txt`, one sentence per line) |
| `model/generate_color.py` | posters and banners: colour backgrounds, outlines, shadows, stretched kashida |
| `model/generate_numbers.py` | dates, money, phone numbers, in Latin, Arabic-Indic and Persian digits |
| `model/generate_newfonts.py` | lines in a second font folder, `Fonts_extra/` (fonts checked for every Sindhi letter) |
| `model/generate_notebook.py` | "handwriting": a pen-like font (`--font`) on ruled notebook paper, word wobble, bold, italic, kashida drawn only in the image |
| `model/generate_gaps.py` | the reader's weak spots: white-on-black headlines, land-record numbers, Urdu, vowel-marked text, column pieces joined with " \| " |

Keep at least one font out of all synthetic data and test on it: set `SINDHI_HELD_OUT_FONT` to its file name
and no generator will use it. Then you can see whether the reader learned letter shapes or just memorised
fonts. `make_synth.py` lists which characters each font in `Fonts/` has on first use (`font_glyph_map.json`).

## Unwarping curled pages

Photos of thick books curl near the binding, which bends the lines. We flatten such photos **before** line
detection with a separate document-unwarping model, for example
[UVDoc](https://github.com/tanguymagne/UVDoc) (a grid-based unwarping network). It is not part of this
repository; plug any unwarper in front of `ocr_page.py`:

```python
flat = unwarper(gray)                   # same size, page flattened
blocks = reading_order(detector.detect(flat))
```

Use it only for photos: on flat scans it can blur the text slightly.

## Repository layout

```
ocr_page.py              read page images end to end
evaluate.py              score readers on labelled line images
download_weights.py      fetch the trained weights (GitHub release)
character_dictionary.txt reader's 267 classes
make_synth.py            synthetic line rendering (HarfBuzz + FreeType)
model/                   line reader: network, decoding, reading order, heh rules, training, generators
linedet/                 line detector: network, detection + reading order, synthetic pages, training
layout/                  page layout, tables, straightening, newspaper auto-labels, training
newspaper/               newspaper layout: model, line-map input, column grid, stories in reading order
benchmark/               comparison with other Sindhi OCR systems: results and scripts
```

## License

The model code and trained weights are MIT licensed, see [LICENSE](LICENSE). Made by Hello Sindh.
