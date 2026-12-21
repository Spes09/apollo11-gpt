# Experiment log

One entry per change or run: date, what changed, seed, result, what I think it means.

## 2026-11-09: Data preparation (week 1)

**Sources:** three Apollo 11 transcripts from NASA, all with a text layer (0 empty pages, no OCR needed).

First-pass cleaning (before the re-clean below):

| File | Pages | Raw chars | Clean chars |
|------|-------|-----------|-------------|
| as11-cm | 248 | 285,966 | 285,471 |
| as11-pao | 633 | 1,101,556 | 1,093,642 |
| as11-tec | 626 | 842,287 | 829,675 |

**What I removed:**
- Page headers, footers and page numbers: lines near the top or bottom of a page that repeat on at least 30% of pages. Caught `END OF TAPE` (pao) and `Page #` and `(GOSS NET #) Tape #/#` (tec). Nothing caught in cm.
- Non-ASCII characters, mostly OCR artifacts: `°`, `·`, `¢`, `£`, `¥` and a few others (under 0.1% of the text).
- Extra spaces and runs of blank lines.

**What I kept:** speaker tags and timestamps. They are part of what the model should learn.

**Split:** each file 90/10, contiguous, so validation covers all three sources.

**Known gaps (to check):**
- [ ] Leftover headers in cm and pao (check the most repeated lines).
- [ ] Rare junk symbols still in the vocab (`{ | } ~ ^ _ \`): count them and look at their context.
- [ ] Whether the dropped `°` was real degree signs.
- [x] Whether to keep front matter and junk lines: resolved in the re-clean below.

## 2026-11-25: Re-clean

- Cut the cover page (cm: 1,978 chars) and removed junk lines (cm: 60 lines of OCR garbage). Same page-junk rule as before. Details per file: data/cleaning_log.txt.
- Result: vocabulary 93 (was 94). Train 1,978,353 chars, val 219,818 chars (90/10 per file, contiguous).
- Decision: keep speaker tags and timestamps; everything else on the gap list stays open.

## 2026-11-25: Bigram baseline (makemore/bigram.py)

- Re-cleaned data, vocab 93, +1 smoothing. Uniform 4.533, train NLL 2.556, val NLL 2.618.
- This val loss (2.618) is the reference line in every plot.

## 2026-12-09: Run 1, baseline transformer

- Seed 1337. batch 16, block_size 32, n_embd 64, n_head 4, n_layer 4, dropout 0.0, lr 1e-3 (AdamW), 10,000 steps, eval every 200 steps over 200 batches.
- 0.213M params. Final train 1.4632, val 1.6526 (last row of logs/losses_run1.csv); bigram val 2.618.
- Earlier run before the attention-scaling fix (scale by head size instead of block size): train 1.448, val 1.636, not saved.
- Files: logs/loss_run1.png, logs/losses_run1.csv, logs/sample_run1.txt.
- Samples show timestamps, speaker tags and "Over." endings; most words are still garbled.

## 2026-12-17: Ablations (layers, context length) and controls

- Same seed (1337), 10,000 steps, lr 1e-3, dropout 0.0 as run 1; only the named variable changes. Table: logs/results.md. Curves: logs/compare_val.png.
- Reproduce: `python makemore/tiny_gpt.py --name <run> --n_layer N --block_size B --batch_size S`.
- Noise: val loss varies by about ±0.02 to 0.04 between consecutive evals, so I compare last-5-eval averages and treat gaps under about 0.04 as inconclusive. Single seed.
- Baseline l4_b32 matches run 1 within noise: final val 1.644 vs 1.653 (same config and seed, new script; GPU runs are not bit-for-bit reproducible). That 0.009 gap is a floor for how small a difference I can trust.
- Layers (block 32): 2/4/6 layers give final val 1.718 / 1.644 / 1.626 (last-5 avg 1.712 / 1.653 / 1.612), 0.114 / 0.213 / 0.313M params, 6.8 / 16.1 / 26.1 min.
- Context at fixed batch 16: block 32/64/128 give 1.644 / 1.577 / 1.540 (last-5 avg 1.653 / 1.575 / 1.546) at nearly equal params and time. But characters per step also grow with block size (512 / 1,024 / 2,048).
- Controls at 512 characters per step: l4_b64_bs8 final val 1.634, l4_b128_bs4 1.650, against the baseline's 1.644. The differences are within noise, so at equal data per step I see no gain from longer context in 10,000 steps. The earlier gain came from seeing more characters per step. l4_b128_bs4 was still improving at the end, so a longer run might change this.
- All l4 runs took about 16 to 19 min, so more characters per step cost almost nothing extra on this GPU.
- Train/val gap is 0.18 to 0.23 in every run, and val loss is still falling at step 10,000 (models not converged).
- Open: longer training, dropout 0.1 to test the gap, a second seed.