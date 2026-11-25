# 04 – Self-attention

## What this shows
The bigram model (project 03) could only see the last token. **Self-attention** lets every token
look back at all earlier tokens and pull in information from the ones that matter. Each token makes
a **query** ("what am I looking for?") and a **key** ("what am I?"); query · key gives a score, softmax
turns the scores into weights that sum to 1, and the token's new vector is the weighted mix.

## Run
```bash
uv run attention.py
```
Add `--check` to also print "Self-check passed." It saves `attention.png`.

## What to observe
- **The first table**: with designed weights, `it -> cat (0.79)`, `sat -> cat (0.93)` and
  `tired -> it (0.74)`. With random weights (an untrained model) `it` looks at `sat`: wrong.
  The math is the same; only the weights differ. Training is what finds good weights.
- **Rows like `on`, `the`, `because`** spread evenly (0.25, 0.20, 0.14). Those words have nothing to
  look for, so every score ties and softmax splits the weight equally.
- **The `it` vector table**: before, `pronoun 1.00`; after, `animal 0.79`. The word "it" now carries
  the meaning of "cat". This is how context flows between tokens.
- **attention.png**: the empty top-right triangle is the causal mask: no token sees the future.

## Three experiments

**1. Change `CAUSAL = True` to `CAUSAL = False`.**
What do you expect the first word `the` to look at now?
→ Row 1 changes from `the (1.00)` to an even spread (`0.10` each) over all 10 words, and `it`
gives a little weight to `was` and `tired`, which come later. Without the mask a model can peek at
the answer during training. That is why GPT-style models always use it (BERT-style models do not,
because they are not trained to predict the next word).

**2. Change `SHARPNESS = 8.0` to `SHARPNESS = 1.0`.**
What happens when a match only scores a little higher than a non-match?
→ `it -> cat` drops from `0.79` to `0.18`, barely above the other words (`0.12`). Softmax
needs big score gaps to make sharp choices. This is also why scores are divided by `sqrt(d)`:
without it, big vectors give huge scores and softmax becomes all-or-nothing.

**3. Change the sentence to `"the dog chased the cat because it was hungry"`.**
What do you expect "it" to point at when there are two animals?
→ `dog 0.46`, `cat 0.46`: a perfect tie. Our weights only check "is it an animal?", so they
cannot decide. Real models use many attention heads, many layers and word positions to resolve
this, and they still sometimes get it wrong.

## Where this appears in real AI engineering
Every transformer layer (GPT, Llama, BERT and the rest) is built around this exact
`softmax(QK^T / sqrt(d)) V` step, repeated with many heads and dozens of layers. The causal mask is
why chat models generate left to right, and the n x n score table is why long context windows cost
so much memory: double the tokens, four times the table.

## Next
Project 05 stacks this attention with a small neural network into a tiny GPT and *trains* the
weights instead of writing them by hand.
