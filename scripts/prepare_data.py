"""Apollo 11 PDFs -> raw text -> cleaned text -> train/val split.

Run from the folder that holds the PDFs:  python pdf-transcript.py
Needs: pip install pypdf
Writes: raw/*.txt, clean/*.txt, train.txt, val.txt, cleaning_log.txt

Cleaning steps, in order (every count goes to cleaning_log.txt):
  1. page junk: lines repeated near the top/bottom of >=30% of pages
  2. cover page: everything before the first INTRODUCTION, if it is near the top
  3. fancy punctuation -> ASCII; any other non-ASCII character is dropped
  4. layout padding: runs of spaces, trailing spaces
  5. junk lines: OCR garbage, i.e. lines that are mostly symbols
  6. blank lines: at most one in a row
"""
import re
from collections import Counter
from pathlib import Path

from pypdf import PdfReader

RAW, CLEAN = Path("raw"), Path("clean")
RAW.mkdir(exist_ok=True)
CLEAN.mkdir(exist_ok=True)
LOG = []

# cover page
MARKER = "INTRODUCTION"
MARKER_WINDOW = 5000     # only trust the marker if it sits this close to the top

# junk lines
MIN_LEN = 8              # shorter lines are never judged as junk
MIN_ALNUM = 0.5          # share of letters/digits a line needs to be kept
TIMESTAMP = re.compile(r"^\s*\d\d \d\d \d\d \d\d")   # e.g. "05 11 10 32 LMP ..."

RARE = 50                # characters used this few times are listed in the log


def log(msg):
    print(msg)
    LOG.append(msg)


# Fancy punctuation -> ASCII. Anything else outside printable ASCII is dropped and counted.
SWAPS = str.maketrans({
    "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
    "\u2013": "-", "\u2014": "-", "\u00a0": " ", "\u2026": "...", "\t": " ",
})


def norm(line):
    # digits -> #, so "PAGE 12" and "PAGE 13" count as the same header
    return re.sub(r"\d+", "#", line.strip())


def strip_page_junk(pages):
    # Lines near the top/bottom of a page that repeat on >=30% of pages are headers,
    # footers or page numbers. shortcut: only checks the first/last 2 lines per page,
    # widen if the log shows headers sitting deeper.
    seen = Counter()
    for p in pages:
        lines = [l for l in p.splitlines() if l.strip()]
        seen.update({norm(l) for l in lines[:2] + lines[-2:]})
    junk = {k for k, n in seen.items() if n >= 0.3 * len(pages)}
    kept = ["\n".join(l for l in p.splitlines() if norm(l) not in junk) for p in pages]
    return "\n".join(kept), junk


def cut_cover(text):
    # The scanned cover page is OCR garbage. The real text starts at INTRODUCTION.
    # Returns (text, chars_cut). Cuts nothing if the marker is missing or far from the top.
    i = text.find(MARKER)
    if 0 <= i < MARKER_WINDOW:
        return text[i:], i
    return text, 0


def is_junk_line(line):
    s = line.strip()
    if len(s) < MIN_LEN or TIMESTAMP.match(s):
        return False                      # too short to judge, or a real timestamp line
    return sum(c.isalnum() for c in s) / len(s) < MIN_ALNUM


def drop_junk_lines(text):
    kept, removed = [], []
    for l in text.split("\n"):
        (removed if is_junk_line(l) else kept).append(l)
    return "\n".join(kept), removed


def clean(text):
    text = text.translate(SWAPS)
    dropped = Counter(c for c in text if c != "\n" and not " " <= c <= "~")
    text = "".join(c for c in text if c == "\n" or " " <= c <= "~")
    text = re.sub(r" {2,}", " ", text)      # collapse runs of spaces (layout padding)
    text = re.sub(r" +\n", "\n", text)      # trailing spaces
    text, junk_lines = drop_junk_lines(text)  # after padding is gone, so it can't skew the ratio
    text = re.sub(r"\n{3,}", "\n\n", text)  # at most one blank line in a row
    return text.strip() + "\n", dropped, junk_lines


for pdf in sorted(Path("data").glob("*.pdf")):
    stem = re.sub(r"\W+", "_", pdf.stem).strip("_")  # "as11-tec (1)" -> "as11_tec_1"
    pages = [p.extract_text() or "" for p in PdfReader(pdf).pages]
    raw = "\n".join(pages)
    (RAW / f"{stem}.txt").write_text(raw, encoding="utf-8")

    text, junk = strip_page_junk(pages)
    text, cover_cut = cut_cover(text)
    text, dropped, junk_lines = clean(text)
    (CLEAN / f"{stem}.txt").write_text(text, encoding="utf-8")

    log(f"\n== {pdf.name} ({len(pages)} pages)")
    log(f"raw: {len(raw)} chars, {len(set(raw))} unique | clean: {len(text)} chars, {len(set(text))} unique")
    log(f"page junk removed (digits shown as #): {sorted(junk)}")
    log(f"cover page cut: {cover_cut} chars" + ("" if cover_cut else f" (no {MARKER} near the top)"))
    log(f"non-ASCII chars dropped: {dict(dropped.most_common(15))}")
    log(f"junk lines removed: {len(junk_lines)}")
    for l in junk_lines[:8]:                 # skim these for false positives
        log(f"    {l.strip()[:80]!r}")
    mid = len(text) // 2
    print(f"--- sample from middle of {stem} ---\n{text[mid:mid + 600]}")

# Split each file 90/10 contiguously, so val has some of every source
# (a split on the concatenated corpus would make val only the last file).
train, val = [], []
for f in sorted(CLEAN.glob("*.txt")):
    t = f.read_text(encoding="utf-8")
    cut = int(len(t) * 0.9)
    train.append(t[:cut])
    val.append(t[cut:])
Path("train.txt").write_text("".join(train), encoding="utf-8")
Path("val.txt").write_text("".join(val), encoding="utf-8")

chars = sorted(set("".join(train + val)))
assert all(c == "\n" or " " <= c <= "~" for c in chars), "non-ASCII slipped through"
freq = Counter("".join(train + val))
log(f"\ntrain: {sum(map(len, train))} chars | val: {sum(map(len, val))} chars")
log(f"vocab size {len(chars)}: {''.join(chars)!r}")
log(f"rare chars (<= {RARE} uses, kept): { {c: n for c, n in sorted(freq.items()) if n <= RARE} }")

Path("cleaning_log.txt").write_text("\n".join(LOG), encoding="utf-8")