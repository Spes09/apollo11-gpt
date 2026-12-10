import torch
import torch.nn as nn
from torch.nn import functional as F
import numpy as np
from pathlib import Path

torch.manual_seed(1337)

DATA = Path(__file__).resolve().parent.parent / 'data'   
train_text = (DATA / 'train.txt').read_text(encoding='utf-8')
val_text = (DATA / 'val.txt').read_text(encoding='utf-8')

chars = sorted(set(train_text + val_text))
vocab_size = len(chars)

stoi = {c: i for i, c in enumerate(chars)}
itos = {i: c for c, i in stoi.items()}
V = len(chars)

def encode(t):
    return np.array([stoi[c] for c in t])

def decode(ids):
    return ''.join(itos[i] for i in ids) 

train_data = torch.tensor(encode(train_text), dtype=torch.long) 
val_data = torch.tensor(encode(val_text), dtype=torch.long)

class Head(nn.Module):
    def __init__(self, head_size, n_embd=64, dropout=0.0):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer("tril", torch.tril(torch.ones(block_size,block_size)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B,T,C = x.shape
        k = self.key(x)
        q = self.query(x)

        wei = q @ k.transpose(-2,-1)*k.shape[-1]**-0.5
        wei = wei.masked_fill(self.tril[:T,:T] == 0, float("-inf"))
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)

        v = self.value(x)

        out = wei @ v
        return out

class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads, head_size, n_embd=64, dropout=0.0):
        super().__init__()
        self.Head = nn.ModuleList([Head(head_size,n_embd=n_embd,dropout=dropout) for _ in range(num_heads)])
        self.proj = nn.Linear(n_embd,n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.Head], dim=-1)
        out = self.dropout(self.proj(out))
        return out

class FeedFoward(nn.Module):
    def  __init__(self, n_embd, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd,n_embd*4),
            nn.ReLU(),
            nn.Linear(n_embd*4,n_embd),
            nn.Dropout(dropout),
            )
    def forward(self, x):
        return self.net(x)

class Block(nn.Module):
    def __init__(self, n_embd, n_head, dropout=0.0):
        super().__init__()
        head_size = n_embd//n_head
        self.sa = MultiHeadAttention(n_head, head_size, n_embd=n_embd, dropout=dropout)
        self.ffwd = FeedFoward(n_embd, dropout=dropout)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self,x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x

class Transformeer(nn.Module):
    def __init__(self, n_embd, n_head, n_layer, device, dropout=0.0):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block(n_embd, n_head=n_head,dropout=dropout) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd,vocab_size)
        self.device = device

    def forward(self,idx,targets=None):
        B,T = idx.shape
        tok_emb = self.token_embedding_table(idx)
        pos_emb = self.position_embedding_table(torch.arange(T,device=self.device))
        x = tok_emb + pos_emb
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)

        if targets is None:
            loss = None
        else:
            B,T,C = logits.shape
            logits = logits.view(B*T,C)
            targets = targets.view(B*T)
            loss = F.cross_entropy(logits,targets)
        return logits,loss
    
    @torch.no_grad()

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]
            logits,loss = self(idx_cond)
            logits = logits[:,-1,:]
            probs = F.softmax(logits,dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx,idx_next), dim=1)
        return idx

batch_size = 16
block_size = 32
max_iters = 10000
eval_interval = 200
learning_rate = 1e-3
device = "cuda" if torch.cuda.is_available() else "cpu"
eval_iters = 200
n_embd = 64
n_head = 4
n_layer = 4
dropout = 0.0

model = Transformeer(n_embd=n_embd, n_head=n_head, n_layer=n_layer, device=device, dropout=dropout)
m = model.to(device)
print(sum(p.numel() for p in m.parameters()) / 1e6, "M parameters")

def get_batch(split):
    data = train_data if split == "train" else val_data
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    return x,y
    

def estimate_loss():
    out = {}
    model.eval()
    for split in ["train", "val"]:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            logits, loss = model(X.to(device), Y.to(device))
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out

steps = []
train_losses = []
valid_losses = []

optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
for epoch in range(max_iters):
    if epoch % eval_interval ==0 or epoch == max_iters-1:
        losses = estimate_loss()
        steps.append(epoch)
        train_losses.append(losses["train"].item())
        valid_losses.append(losses["val"].item())
        print(f"step {epoch}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

    xb, yb = get_batch("train")
    xb, yb = xb.to(device), yb.to(device)

    logits, loss = model(xb,yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

LOGS = Path(__file__).resolve().parent.parent / "logs"
LOGS.mkdir(exist_ok=True)

m.eval()
context = torch.zeros((1, 1), dtype=torch.long, device=device)
sample = decode(m.generate(context, max_new_tokens=2000)[0].tolist())
(LOGS / "sample_run1.txt").write_text(sample, encoding="utf-8")
torch.save(m.state_dict(), LOGS.parent / "ckpt.pt")
print(sample)

import csv
with open(LOGS / "losses_run1.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["step", "train", "val"])
    w.writerows(zip(steps, train_losses, valid_losses))

import matplotlib.pyplot as plt
plt.plot(steps, train_losses, label="train")
plt.plot(steps, valid_losses, label="val")
plt.axhline(2.618, ls="--", color="gray", label="bigram val")
plt.legend()
plt.title("Loss")
plt.xlabel("Step")
plt.ylabel("Loss")
plt.savefig(LOGS / "loss_run1.png", dpi=150)
plt.show()