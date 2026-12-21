# Data

Character-level training data built from the NASA Apollo 11 flight transcripts. This page records where the text came from, how it was cleaned, how it was split, and the baseline losses any model has to beat.

## Source

Three raw NASA transcripts of the Apollo 11 mission (scanned documents with an OCR text layer):

- Onboard Voice Transcription, Command Module (248 pages)
- PAO Mission Commentary Transcript (633 pages in my copy)
- Technical Air-to-Ground Voice Transcription (626 pages)

Downloaded from the [JSC History Collection](https://historycollection.jsc.nasa.gov/JSCHistoryPortal/history/mission_trans/apollo11.htm) (check which source your copy came from; the JSC page lists the PAO file at 629 pages) and the [Apollo Lunar Surface Journal transcripts page](https://nasa.gov/wp-content/uploads/static/history/alsj/a11/a11trans.html), which states that NASA released these raw transcripts to the press with no copyright asserted. The PDFs are not committed to this repo.

## Cleaning

`scripts/prepare_data.py` extracts the text with `pypdf` and cleans it in this order. Every count is written to `cleaning_log.txt` when the script runs.

| Step | What it does | Amount removed |
|---|---|---|
| Page junk | Removes lines that repeat near the top or bottom of at least 30% of pages (headers, footers, page numbers; digits are treated as equal, so "PAGE 12" and "PAGE 13" match) | Patterns removed: cm none; pao `END OF TAPE`; tec `Page #` and `(GOSS NET #) Tape #/#` |
| Cover page | Cuts everything before the first `INTRODUCTION`, only if that word is within the first 5,000 characters. The cover is scanned OCR garbage. | Characters cut: cm 1,978 / pao 0 (no `INTRODUCTION` near the top) / tec 1,300 |
| Punctuation | Curly quotes, long dashes, non-breaking spaces and tabs become plain ASCII | n/a |
| Non-ASCII | Any other character outside printable ASCII is dropped | Characters dropped: cm 122 (`°` 73, `·` 44) / pao 342 (`°` 202, `·` 127) / tec 226 (`°` 116, `¢` 35) |
| Spacing | Runs of spaces are collapsed and trailing spaces removed | n/a |
| Junk lines | Drops lines of 8 or more characters where fewer than half the characters are letters or digits. Lines that start with a timestamp such as `05 11 10 32` are always kept. | Lines removed: cm 60 / pao 43 / tec 147 |
| Blank lines | At most one blank line in a row | n/a |

**Kept on purpose:** letter case, newlines, and speaker tags such as `(TRANQ)` and `(COLUMBIA)`. About 190 rare symbols (`$`, `=`, `+`, `<`, `>`, `#`, `^`, `~`, `}`, `\`) are also kept. Most are OCR noise, but they are about 0.01% of the text, cost the model almost nothing, and keeping them leaves the vocabulary unchanged for every model.

**Known limits:**
- The OCR text has errors throughout (for example `mauaged` for "managed"). These were not corrected by hand.
- Junk filtering judges whole lines, so a line that is mostly good with a few bad characters stays in.

## Split

- 90% train, 10% validation, cut by position (contiguous, no shuffling).
- Each PDF is split separately, so the validation set contains the end of every source. Splitting the joined text would have put only the last file in validation.
- Pairs and training windows never cross the train/val boundary, except at the seams where the three sources are joined (two in train.txt, two in val.txt).

| | Characters |
|---|---|
| Train | 1,978,353 |
| Validation | 219,818 |
| Total | 2,198,171 |

## Vocabulary

93 characters: the newline plus 92 of the 95 printable ASCII characters (space included). Character-level, no tokenizer. The vocabulary is built from train and validation together.

## Baselines

All losses are the average negative log likelihood per character, in nats (natural log), measured on the validation split.

| Model | Train | Validation |
|---|---|---|
| Uniform over 93 characters (`ln 93`) | 4.533 | 4.533 |
| Bigram (character counts, +1 smoothing) | 2.556 | **2.618** |

- The bigram counts pairs on the train split only, adds 1 to every count, and normalizes each row. Code: `makemore/bigram.py`.
- A validation loss of 2.618 means the model is about as uncertain as if it were choosing among 14 equally likely characters each time (`e^2.618 ≈ 13.7`).
- **A transformer on this data needs a validation loss clearly below 2.618 to count as having learned more than which character tends to follow which.**

## Reproduce

```
python scripts/prepare_data.py <folder-with-the-pdfs>
```

Move the resulting `train.txt` and `val.txt` into `data/`, then run `python makemore/bigram.py`. The printed sizes and losses should match the tables above.
