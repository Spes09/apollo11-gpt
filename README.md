# apollo11-gpt

A small GPT-style transformer, written from scratch in PyTorch and trained character by character on the Apollo 11 mission transcripts. The best configuration (0.22M parameters) reaches a validation loss of **1.54** against **2.62** for a bigram baseline, about 4.7 versus 13.7 effective choices per character.

The main finding is a negative one: the biggest gain in my ablations came from showing the model more characters per step, not from a longer context window, and I found that out only by adding a control run. Details below.

## Results

Validation loss (nats per character) after 10,000 steps, seed 1337, single run per row. Bigram baseline: 2.618. Uniform guessing over the 93-character vocabulary: 4.533.

| Run | Layers | Context | Batch | Params | Val loss | Train/val gap | Minutes |
|-----|-------:|--------:|------:|-------:|---------:|--------------:|--------:|
| l2_b32 | 2 | 32 | 16 | 0.114M | 1.718 | 0.195 | 6.8 |
| l4_b32 (baseline) | 4 | 32 | 16 | 0.213M | 1.644 | 0.184 | 16.1 |
| l6_b32 | 6 | 32 | 16 | 0.313M | 1.626 | 0.220 | 26.1 |
| l4_b64 | 4 | 64 | 16 | 0.215M | 1.577 | 0.227 | 18.7 |
| l4_b128 | 4 | 128 | 16 | 0.219M | **1.540** | 0.219 | 18.3 |
| l4_b64_bs8 (control) | 4 | 64 | 8 | 0.215M | 1.634 | 0.201 | 19.2 |
| l4_b128_bs4 (control) | 4 | 128 | 4 | 0.219M | 1.650 | 0.181 | 18.8 |

![Validation loss by run](logs/compare_val.png)

### What the runs show

- **Every model beats the bigram by about 0.9 to 1.1 nats.** The transformer learns the transcript format: timestamps, speaker tags such as `CC`, `CMP` and `CAPCOM`, and "Over." endings. Most individual words are still garbled at this size.
- **More characters per step helped, and was almost free.** Going from context 32 to 128 at batch 16 lowered val loss by about 0.1 and cost about 2 extra minutes on my GPU.
- **But that gain is not about context length.** The two control runs keep characters per step at 512 (context 64 with batch 8, context 128 with batch 4). Both land within noise of the baseline (1.634 and 1.650 vs 1.644). At equal data per step I see no benefit from a longer context in 10,000 steps. The batch-4 run was still improving at the end, so this could change with longer training.
- **Depth helps modestly.** 2 to 4 layers gives about 0.07, 4 to 6 layers about 0.02 to 0.04, at roughly 5 extra minutes per layer.
- **The train/val gap is 0.18 to 0.23 in every run, and val loss is still falling at step 10,000.** None of these models has converged.
- **Noise:** val loss moves by about 0.02 to 0.04 between consecutive evaluations, and two runs of the same configuration ended 0.009 apart. I treat differences under about 0.04 as inconclusive.

### Sample output

From `l4_b128` (1.54 val loss), unedited, first lines of a 2,000-character sample:

```
CAPCOM Roger, coorse receing them constracted track:ar direction
NDHEC neequant the damtion DRANF. Over.
CAPCOM Loned, Haver you
toome make a - would be took able ton.
SC If Okay.
SC Roger, we're much centihes on you can docurr. Over.
05 07 11 06 LMP Yes. I_' might up second.
O1 00 37 12 CDR Readback.
```

Full samples for every run are in `logs/sample_*.txt`.

## Model

A decoder-only transformer with pre-layer-norm blocks, multi-head causal self-attention, a 4x ReLU feed-forward layer, learned token and position embeddings, and AdamW (learning rate 1e-3, batch 16, embedding size 64, 4 heads unless noted). Character-level vocabulary of 93 symbols. All of it is in `makemore/tiny_gpt.py`, with every hyperparameter exposed as a command-line flag.

## Data

Three raw NASA transcripts of the Apollo 11 mission, extracted from PDF with `pypdf`:

| File | What it is |
|------|-----------|
| `AS11_CM.PDF` | Command module onboard voice transcript |
| `AS11_PAO.PDF` | Public affairs (PAO) mission commentary |
| `AS11_TEC.PDF` | Technical air-to-ground voice transcript |

Sources: the [JSC History Collection](https://historycollection.jsc.nasa.gov/JSCHistoryPortal/history/mission_trans/apollo11.htm) and the [Apollo Lunar Surface Journal transcripts page](https://nasa.gov/wp-content/uploads/static/history/alsj/a11/a11trans.html). The Journal's page says NASA released these raw transcripts to the press and asserts no copyright on them.

After cleaning there are about 2.2M characters (1,978,353 train and 219,818 validation, split 90/10 contiguously within each file so validation covers all three sources).

Cleaning decisions, in short: remove repeated page headers, footers and page numbers; cut cover pages and OCR-garbage lines; map smart quotes and dashes to ASCII; drop other non-ASCII characters (mostly OCR artifacts, under 0.1% of text); collapse whitespace. Speaker tags and timestamps are kept on purpose. The full write-up is in [`data/DATA.md`](data/DATA.md), per-file numbers in `data/cleaning_log.txt`, and the day-by-day record in [`logs/experiment_log.md`](logs/experiment_log.md).

Known limitations: some OCR noise remains (a few rare symbols are still in the vocabulary), and the transcripts contain garbled passages marked as such in the source.

## Reproduce

```bash
pip install -r requirements.txt

# The cleaned train/val text is committed, so you can skip straight to training.
# To rebuild it from the PDFs: download the three files from the source pages
# above into one folder (lowercase .pdf extension), then
python scripts/prepare_data.py <folder-with-the-pdfs>
# and move the resulting train.txt and val.txt into data/

# One run (about 16 minutes on a consumer GPU):
python makemore/tiny_gpt.py --name l4_b32

# Everything in the results table plus the comparison table and plot (about 2 hours on a GPU):
python scripts/reproduce.py
```

Each run writes `logs/losses_<name>.csv`, `loss_<name>.png`, `sample_<name>.txt` and a row in `logs/results.csv`; `makemore/compare.py` turns those into `logs/results.md` and `logs/compare_val.png`. Checkpoints (`ckpt_<name>.pt`) are saved in the repo root and not committed.

## Repository layout

```
makemore/tiny_gpt.py     model and training script (all hyperparameters as flags)
makemore/compare.py      builds the results table and combined plot
makemore/bigram.py       bigram baseline (val NLL 2.618)
scripts/prepare_data.py  PDF extraction, cleaning, train/val split
scripts/reproduce.py     runs every configuration in the table
data/                    cleaned text, train/val files, cleaning log, data write-up
logs/                    per-run losses, plots, samples, results table, experiment log
micrograd/               micrograd built along with the lecture
```

## What I would do next

- Train longer (30,000+ steps) for the baseline and the 128-context model, since every run was still improving, and re-test the context-length question with the batch-size confound removed.
- Add dropout (0.1, 0.2) to see whether it narrows the train/val gap.
- Repeat the baseline with several seeds to replace the rough noise estimate with a measured one.
- Try a subword tokenizer, which should help with the garbled words.

## Credits

Built while following Andrej Karpathy's [Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html) lectures (micrograd, makemore, and "Let's build GPT"). Transcripts are from NASA.