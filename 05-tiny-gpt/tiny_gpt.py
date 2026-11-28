# /// script
# requires-python = ">=3.10"
# dependencies = ["torch", "numpy"]  # numpy only silences a torch warning
# ///
"""Tiny GPT: a real transformer, trained from scratch on one short story, on a laptop CPU.

1. Each character becomes a token id, then a vector (token embedding + position embedding).
2. Each block: causal self-attention (project 04) lets tokens look back, then a small MLP thinks.
3. The last layer gives a score for every possible next character (project 03's job).
4. Training nudges ALL the weights to make the true next character more likely.
"""
import math, sys, time
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
STEPS = 800         # training steps; each step looks at BATCH windows of text
BLOCK = 64          # context length: how many earlier characters the model can see
N_LAYER = 2         # how many transformer blocks are stacked
N_HEAD = 4          # attention heads per block, each can look for something different
N_EMBD = 64         # size of each token's vector
BATCH = 32
LR = 1e-3
DROPOUT = 0.2      # randomly hide 20% of signals while training, so the model cannot just memorize
torch.manual_seed(0)

# --- Data: characters -> ids -----------------------------------------------
text = (Path(__file__).parent / "story.txt").read_text()
chars = sorted(set(text))
stoi = {c: i for i, c in enumerate(chars)}
encode = lambda s: [stoi[c] for c in s]
decode = lambda ids: "".join(chars[i] for i in ids)
data = torch.tensor(encode(text))
split = int(0.9 * len(data))   # last 10% is held out: the model never trains on it
train_data, val_data = data[:split], data[split:]
V = len(chars)

def get_batch(d):
    # pick random windows; the target is the same window shifted one character left
    ix = torch.randint(len(d) - BLOCK - 1, (BATCH,))
    x = torch.stack([d[i:i + BLOCK] for i in ix])
    y = torch.stack([d[i + 1:i + BLOCK + 1] for i in ix])
    return x, y

# --- The model ---------------------------------------------------------------
class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(N_EMBD), nn.LayerNorm(N_EMBD)
        self.qkv = nn.Linear(N_EMBD, 3 * N_EMBD)   # queries, keys and values in one matrix
        self.proj = nn.Linear(N_EMBD, N_EMBD)
        self.mlp = nn.Sequential(nn.Linear(N_EMBD, 4 * N_EMBD), nn.GELU(), nn.Linear(4 * N_EMBD, N_EMBD))
        self.drop = nn.Dropout(DROPOUT)
        self.register_buffer("mask", torch.tril(torch.ones(BLOCK, BLOCK)).bool())

    def attention(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        # split each vector into N_HEAD smaller pieces so every head attends on its own
        q, k, v = [t.view(B, T, N_HEAD, C // N_HEAD).transpose(1, 2) for t in (q, k, v)]
        scores = q @ k.transpose(-2, -1) / math.sqrt(C // N_HEAD)        # same formula as project 04
        scores = scores.masked_fill(~self.mask[:T, :T], float("-inf"))  # causal: no peeking ahead
        out = self.drop(F.softmax(scores, dim=-1)) @ v
        return self.proj(out.transpose(1, 2).reshape(B, T, C))

    def forward(self, x):
        # "x +" is the residual connection: each layer adds to the vector instead of replacing it,
        # which keeps training stable when blocks are stacked
        x = x + self.attention(self.ln1(x))   # tokens share information
        x = x + self.drop(self.mlp(self.ln2(x)))         # each token thinks about what it gathered
        return x

class TinyGPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok = nn.Embedding(V, N_EMBD)
        self.pos = nn.Embedding(BLOCK, N_EMBD)   # attention alone ignores order; this adds it back
        self.blocks = nn.Sequential(*[Block() for _ in range(N_LAYER)])
        self.ln = nn.LayerNorm(N_EMBD)
        self.head = nn.Linear(N_EMBD, V)         # one score per possible next character

    def forward(self, idx):
        x = self.tok(idx) + self.pos(torch.arange(idx.shape[1]))
        return self.head(self.ln(self.blocks(x)))

    @torch.no_grad()
    def generate(self, prompt, n=200):
        self.eval()
        idx = torch.tensor([encode(prompt)])
        for _ in range(n):
            logits = self(idx[:, -BLOCK:])[:, -1]   # only the last position predicts the next char
            nxt = torch.multinomial(F.softmax(logits, dim=-1), 1)
            idx = torch.cat([idx, nxt], dim=1)
        return decode(idx[0].tolist())

@torch.no_grad()
def eval_loss(model, d, n=20):
    model.eval()   # turn dropout off to measure
    return sum(F.cross_entropy(model(x).view(-1, V), y.view(-1)).item()
               for x, y in (get_batch(d) for _ in range(n))) / n

# --- Baseline: a bigram table (project 03) on the same split ------------------
counts = torch.ones(V, V)   # +1 smoothing so unseen pairs are not impossible
for a, b in zip(train_data[:-1], train_data[1:]):
    counts[a, b] += 1
probs = counts / counts.sum(1, keepdim=True)
bigram_val = -probs[val_data[:-1], val_data[1:]].log().mean().item()

# --- Train ---------------------------------------------------------------------
model = TinyGPT()
n_params = sum(p.numel() for p in model.parameters())
print(f"Story: {len(text)} characters, {V} unique. Model: {n_params:,} parameters.\n")
print("BEFORE training (random weights):")
print("  " + model.generate("the fox ", 120).replace("\n", "\n  ") + "\n")

opt = torch.optim.AdamW(model.parameters(), lr=LR)
start_val = eval_loss(model, val_data)
print(f"{'step':>6} {'train loss':>11} {'val loss':>9}")
t0 = time.time()
for step in range(STEPS + 1):
    if step % 100 == 0:
        print(f"{step:>6} {eval_loss(model, train_data):>11.3f} {eval_loss(model, val_data):>9.3f}")
    if step == STEPS:
        break
    model.train()   # dropout on while learning
    x, y = get_batch(train_data)
    loss = F.cross_entropy(model(x).view(-1, V), y.view(-1))
    opt.zero_grad()
    loss.backward()    # work out how each weight should change to lower the loss
    opt.step()         # change them a little
end_val = eval_loss(model, val_data)

print(f"\nTrained in {time.time() - t0:.0f}s.")
print(f"Val loss: uniform guess {math.log(V):.2f} | bigram table {bigram_val:.2f} | tiny GPT {end_val:.2f}")
print("\nAFTER training:")
print("  " + model.generate("the fox ", 300).replace("\n", "\n  "))

# --- Self-check ------------------------------------------------------------------
# 1. Training must clearly help, and beat a model that only sees one character back.
assert end_val < start_val - 1.5, "val loss did not drop enough (too few steps, or memorizing?)"
assert end_val < bigram_val, "the transformer should beat the bigram table"
# 2. Causal mask: changing a LATER character must not change predictions for earlier ones.
x = train_data[:BLOCK].unsqueeze(0).clone()
with torch.no_grad():
    before = model(x)[0, :10]
    x[0, 10:] = 0
    after = model(x)[0, :10]
assert torch.allclose(before, after), "the model peeked at future characters"
if "--check" in sys.argv:
    print("\nSelf-check passed.")
