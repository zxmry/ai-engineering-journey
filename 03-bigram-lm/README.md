# 03 – Bigram language model

## What this shows
A language model does one thing: given what came before, give a probability for every possible
next token. This one only looks at the **last character**, so the whole model is a 26 x 26 table
of counts turned into probabilities. Training lowers the **loss** (average surprise on the true next
character), and generating text is just sampling from the table again and again.

## Run
```bash
uv run bigram.py
```

## What to observe
- **`after 'h' -> 'e' 0.81`**: the model learned that "h" is usually followed by "e" (from "the"),
  just from counting. Nobody told it English spelling.
- **The loss table**: uniform guessing scores `3.258` (= log 26). The bigram scores about `1.65` on
  **test** text it never counted. Perplexity `5.2` means it is as unsure as picking among ~5
  characters instead of 26.
- **Generated text**: the uniform line is random letters. The bigram lines produce `the`, `and`,
  `whe`: real fragments, but no real sentences, because one character of memory is not enough.

## Three experiments

**1. Change `SMOOTH = 0.1` to `SMOOTH = 0.0`.**
What do you expect the test loss to be when unseen pairs get zero probability?
→ Train loss improves a little (`1.656`), but test loss becomes `inf`. The test text contains a
pair the model never saw, so it says "impossible", and log(0) is minus infinity. One impossible
event ruins the whole score. That is why real models never give a token exactly zero probability.

**2. Change `SMOOTH = 0.1` to `SMOOTH = 100.0`.**
What happens when the fake counts drown out the real counts?
→ Loss rises to about `3.09`, almost uniform, and the samples turn back into random letters. The
model now trusts its prior more than the data. Too much smoothing = learning nothing.

**3. Change `TEMP = 1.0` to `TEMP = 0.3`.**
What do you expect from "safer" sampling?
→ `'the the the the the athe the the...'`. Low temperature always picks the most likely next
character, so the model falls into a loop. Temperature trades variety against safety; project 06
explores this on a real LLM.

## Where this appears in real AI engineering
Every LLM (GPT, Llama and the rest) is trained with this exact loss:
cross-entropy on the next token. The difference is that a transformer looks at thousands of
previous tokens instead of one, and learns the table with a neural network instead of counting.
Perplexity is still a standard metric for comparing language models.

## Next
Project 04 builds self-attention: the mechanism that lets a model look at *all* previous tokens,
not just the last one.
