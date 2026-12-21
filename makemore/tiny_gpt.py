"""Char-level GPT on the Apollo 11 transcripts. One command per run, e.g.

    python makemore/tiny_gpt.py --name l6_b32 --n_layer 6

Writes logs/losses_<name>.csv, loss_<name>.png, sample_<name>.txt, appends a row
to logs/results.csv, and saves ckpt_<name>.pt (gitignored) in the repo root.
"""
import argparse
import csv
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F

p = argparse.ArgumentParser()
p.add_argument("--name", default="run1")
p.add_argument("--seed", type=int, default=1337)
p.add_argument("--n_layer", type=int, default=4)
p.add_argument("--n_head", type=int, default=4)
p.add_argument("--n_embd", type=int, default=64)
p.add_argument("--block_size", type=int, default=32)
p.add_argument("--batch_size", type=int, default=16)
p.add_argument("--dropout", type=float, default=0.0)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--max_iters", type=int, default=10000)
p.add_argument("--eval_interval", type=int, default=200)
p.add_argument("--eval_iters", type=int, default=200)
args = p.parse_args()
assert args.n_embd % args.n_head == 0, "n_embd must be divisible by n_head"

name = args.name
n_layer, n_head, n_embd = args.n_layer, args.n_head, args.n_embd
block_size, batch_size, dropout = args.block_size, args.batch_size, args.dropout
learning_rate, max_iters = args.lr, args.max_iters
eval_interval, eval_iters = args.eval_interval, args.eval_iters
device = "cuda" if torch.cuda.is_available() else "cpu"
BIGRAM_VAL = 2.618

torch.manual_seed(args.seed)

ROOT = Path(__file__).resolve().parent.parent
DATA, LOGS = ROOT / "data", ROOT / "logs"
LOGS.mkdir(exist_ok=True)
train_text = (DATA / "train.txt").read_text(encoding="utf-8")
val_text = (DATA / "val.txt").read_text(encoding="utf-8")

chars = sorted(set(train_text + val_text))
vocab_size = len(chars)
stoi = {c: i for i, c in enumerate(chars)}
itos = {i: c for c, i in stoi.items()}


def encode(t):
    return np.array([stoi[c] for c in t])


def decode(ids):
    return "".join(itos[i] for i in ids)


train_data = torch.tensor(encode(train_text), dtype=torch.long)
val_data = torch.tensor(encode(val_text), dtype=torch.long)


class Head(nn.Module):
    def __init__(self, head_size, n_embd, dropout):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)
        q = self.query(x)
        wei = q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)
        return wei @ self.value(x)


class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads, head_size, n_embd, dropout):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size, n_embd, dropout) for _ in range(num_heads)])
        self.proj = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        return self.dropout(self.proj(out))


class FeedForward(nn.Module):
    def __init__(self, n_embd, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    def __init__(self, n_embd, n_head, dropout):
        super().__init__()
        self.sa = MultiHeadAttention(n_head, n_embd // n_head, n_embd, dropout)
        self.ffwd = FeedForward(n_embd, dropout)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x


class Transformer(nn.Module):
    def __init__(self, n_embd, n_head, n_layer, dropout):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block(n_embd, n_head, dropout) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        x = self.token_embedding_table(idx) + self.position_embedding_table(torch.arange(T, device=idx.device))
        x = self.ln_f(self.blocks(x))
        logits = self.lm_head(x)
        if targets is None:
            return logits, None
        B, T, C = logits.shape
        return logits, F.cross_entropy(logits.view(B * T, C), targets.view(B * T))

    @torch.no_grad()
    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            logits, _ = self(idx[:, -block_size:])
            probs = F.softmax(logits[:, -1, :], dim=-1)
            idx = torch.cat((idx, torch.multinomial(probs, num_samples=1)), dim=1)
        return idx


model = Transformer(n_embd, n_head, n_layer, dropout).to(device)
n_params = sum(p.numel() for p in model.parameters())
print(f"{name}: {n_params / 1e6:.3f} M parameters, device {device}, vocab {vocab_size}")


def get_batch(split):
    data = train_data if split == "train" else val_data
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i + block_size] for i in ix])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ["train", "val"]:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            losses[k] = model(X, Y)[1].item()
        out[split] = losses.mean().item()
    model.train()
    return out


steps, train_losses, val_losses = [], [], []
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
t0 = time.time()
for step in range(max_iters):
    if step % eval_interval == 0 or step == max_iters - 1:
        losses = estimate_loss()
        steps.append(step)
        train_losses.append(losses["train"])
        val_losses.append(losses["val"])
        print(f"step {step}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

    xb, yb = get_batch("train")
    _, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
minutes = (time.time() - t0) / 60

model.eval()
context = torch.zeros((1, 1), dtype=torch.long, device=device)
sample = decode(model.generate(context, max_new_tokens=2000)[0].tolist())
(LOGS / f"sample_{name}.txt").write_text(sample, encoding="utf-8")
torch.save(model.state_dict(), ROOT / f"ckpt_{name}.pt")
print(sample)

with open(LOGS / f"losses_{name}.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["step", "train", "val"])
    w.writerows(zip(steps, train_losses, val_losses))

row = {
    "name": name, "seed": args.seed, "n_layer": n_layer, "n_head": n_head, "n_embd": n_embd,
    "block_size": block_size, "batch_size": batch_size, "dropout": dropout, "lr": learning_rate,
    "max_iters": max_iters, "params_M": round(n_params / 1e6, 3),
    "final_train": round(train_losses[-1], 4), "final_val": round(val_losses[-1], 4),
    "best_val": round(min(val_losses), 4), "minutes": round(minutes, 1),
}
results = LOGS / "results.csv"
is_new = not results.exists()
with open(results, "a", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(row))
    if is_new:
        w.writeheader()
    w.writerow(row)

plt.plot(steps, train_losses, label="train")
plt.plot(steps, val_losses, label="val")
plt.axhline(BIGRAM_VAL, ls="--", color="gray", label="bigram val")
plt.legend()
plt.title(f"Loss: {name}")
plt.xlabel("Step")
plt.ylabel("Loss")
plt.savefig(LOGS / f"loss_{name}.png", dpi=150)
print(f"done in {minutes:.1f} min: final val {val_losses[-1]:.4f}")
