import torch
import numpy as np
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / 'data'   # makemore/ -> tiny-gpt/data
train_text = (DATA / 'train.txt').read_text(encoding='utf-8')
val_text = (DATA / 'val.txt').read_text(encoding='utf-8')

# vocab from BOTH cleaned files
chars = sorted(set(train_text + val_text))
stoi = {c: i for i, c in enumerate(chars)}
itos = {i: c for c, i in stoi.items()}
V = len(chars)

def encode(t):
    return np.array([stoi[c] for c in t])

def decode(ids):
    return ''.join(itos[i] for i in ids)

# encode each split on its own: never join them into one array
train = encode(train_text)
val = encode(val_text)

# bigram pairs inside each split: previous index -> next index
xs, ys = train[:-1], train[1:]
xs_val, ys_val = val[:-1], val[1:]

# checks
print('vocab', V, '| train', len(train), '| val', len(val))
print('pairs', len(xs), len(xs_val))                  # one fewer than chars in each split
assert decode(encode('Apollo 11')) == 'Apollo 11'      # round trip
print(decode(train[:40])) 

N = torch.zeros((V, V), dtype=torch.int32)

for ch1, ch2 in zip(train_text, train_text[1:]):
    N[stoi[ch1], stoi[ch2]] += 1

P = (N + 1).float()
P /= P.sum(1, keepdims=True)
assert torch.allclose(P.sum(1), torch.ones(V))
assert N.sum().item() == len(train_text) - 1

g = torch.Generator().manual_seed(2147483647)
for _ in range(5):
    ix, out = 0, []
    for _ in range(200):        # fixed length, not "until index 0"
        ix = torch.multinomial(P[ix], num_samples=1, generator=g).item()
        out.append(itos[ix])
    print(repr(''.join(out)))

xs_t, ys_t = torch.from_numpy(xs).long(), torch.from_numpy(ys).long()
xs_val_t, ys_val_t = torch.from_numpy(xs_val).long(), torch.from_numpy(ys_val).long()

def nll(P, x, y):
    return -P[x, y].log().mean().item()

# first 10 pairs, to inspect individual probabilities
for ch1, ch2 in list(zip(train_text, train_text[1:]))[:10]:
    prob = P[stoi[ch1], stoi[ch2]]
    print(f'{ch1!r}{ch2!r}: {prob:.4f} {prob.log():.4f}')

print('uniform  ', np.log(V))
print('train nll', nll(P, xs_t, ys_t))
print('val nll  ', nll(P, xs_val_t, ys_val_t))