# 05 – Tiny GPT

## What this shows
A GPT is just the pieces from projects 03 and 04 stacked together: embeddings, causal
self-attention, a small neural network (MLP), and a "predict the next character" head. Here all of it
is **trained** from random weights on a 3,000-character story, in about 10 seconds on a laptop CPU.
Nothing is written by hand: the model finds its own attention weights.

## Run
```bash
uv run tiny_gpt.py
```
Add `--check` to also print "Self-check passed." The first run downloads PyTorch (about 130 MB).

## What to observe
- **BEFORE training**: random letters like `xlmlga,ydbrn`. Random weights know nothing.
- **The loss table**: train loss and val loss both fall from `3.49` (pure guessing among 29 characters).
  Val loss is measured on the last 10% of the story, which the model never trains on.
- **The val loss line**: `bigram table 1.97 | tiny GPT 1.45`. The bigram from project 03 sees one
  character back; the GPT sees 64. More context = better guesses.
- **Around step 700 to 800**: train loss keeps falling (`0.60 → 0.49`) but val loss turns up
  (`1.37 → 1.43`). The model is starting to memorize the story instead of learning English.
- **AFTER training**: real words (`the fox said`, `the rabbit`, `the river`), sentence shape, and
  full stops, from a model that started with nothing but character ids.

## Three experiments

**1. Change `DROPOUT = 0.2` to `DROPOUT = 0.0`.**
What do you expect when nothing stops the model from memorizing?
→ Val loss is best near step 500 (`1.40`), then climbs to `1.81` by step 800 while train loss drops
to `0.33`. Dropout randomly hides parts of the signal during training, so the model cannot rely on
memorized shortcuts. It is one of the main tools against overfitting.

**2. Change `BLOCK = 64` to `BLOCK = 2`.**
What happens when the model can only see the last 2 characters?
→ Val loss stalls near `1.67`: a bit better than the bigram (`1.97`), far worse than `1.45`. The text
is pronounceable nonsense (`thex hall up the the ne clen`). Attention can only use context that fits
in the window. That is why "context length" is a headline number for every LLM.

**3. Change `STEPS = 800` to `STEPS = 3000`.**
More training is better, right?
→ After training, the output is the story copied word for word (`the fox ran down to the river to
drink.`), and val loss rises to `2.35`, worse than the bigram. The self-check fails on purpose:
`val loss did not drop enough`. The model memorized its training data. With a tiny dataset, more
steps make it worse on new text. Real labs watch val loss and stop early.

## Where this appears in real AI engineering
GPT-2, Llama and other decoder models use this same block (attention + MLP + residual + layer
norm), just with about 10,000 times more parameters, a word-piece tokenizer (project 01) instead of
characters, and trillions of training tokens. Overfitting, early stopping and context length are
everyday decisions when you train or fine-tune a model.

## Next
Project 06 takes a real model through Ollama and changes only *how the next token is picked*
(temperature, top-k, top-p). Our `generate` uses plain random sampling from the softmax.
