# 06 – Sampling

## What this shows
A language model does not output text. It outputs a **probability for every possible next token**.
*Sampling* is the separate step that picks one, and you control it. Temperature, top-k and top-p are
three small pieces of code that reshape the probabilities before the pick. They can make the same model
dull and repeatable or creative and unhinged.

## Run
Ollama must be running with `llama3.2:3b` pulled.
```bash
uv run sampling.py
```
It takes about 5 seconds. The last line is `Self-check passed.`

## What to observe
- **Table 1, column `T=1.0`**: these are the model's real odds after "...there lived a". `' young'` has
  `73.7%`, `' poor'` has `9.2%`, and a long tail of `' kind'`, `' wise'`, `' girl'` follows.
- **Same row, left to right**: `' young'` goes `100% → 98% → 73.7% → 30.8%` as temperature rises.
  Low T makes the leader stronger. High T flattens everything toward equal.
- **`top-k=3`**: exactly 3 tokens survive, and they share all the probability (`' young'` rises to 86.5%).
- **`top-p=0.5`**: only `' young'` survives, because it alone already covers more than 50%.
- **Table 2, `distinct` column**: greedy always picks 1 token. T=0.5 picks 5. T=1.0 and T=2.0 use all
  20 candidates.
- **Part 3**: `T=0` writes the same sentence three times (`young girl named Maria`). `T=0.8, top-p=0.9`
  gives three different, sensible stories. `T=2.0` starts to drift (`Vähinema main street`,
  `passing away courage`).

## Three experiments

**1. Change `PROMPT` to `"The capital of France is"`.**
Should a fact question use the same settings as a story?
→ At `T=1.0`, `' Paris'` has 67%. At `T=2.0`, it drops to 27%. In part 3, two of the three `T=2.0`
runs never say Paris (`its heart, their cities the hearts...`). For facts, code, and JSON you want
low temperature. Creativity is randomness, and randomness is a bug when there is one right answer.

**2. In `SETTINGS`, change `top_p=0.5` to `top_p=0.9`.**
How many tokens will survive now?
→ 6 tokens instead of 1. Top-p is *adaptive*. When the model is sure, it keeps few tokens. When the
model is unsure, it keeps many. Top-k always keeps exactly k, even when only one token makes sense.
That is why most APIs default to top-p rather than top-k.

**3. In part 3, change `temperature=2.0` to `temperature=5.0`.**
What happens when every token is nearly equally likely?
→ The top token's share falls to about 11%. The text breaks apart within a few words
(`humans cohabitled beings used his heart alone into which`). One unlucky pick goes into the context,
the model must continue from it, and errors pile up. Ollama's `top_k=100` is the only thing keeping
it from picking random words out of all 128,000 tokens.

## Where this appears in real AI engineering
Every LLM API has `temperature` and `top_p` parameters, and choosing them is a daily decision.
Use near 0 for extraction, classification, and code. Use 0.7 to 1.0 for chat and writing. Use a fixed
`seed` for reproducible tests. Evals (project 10) often run at T=0 so that scores do not change
between runs.

## Next
Project 07 keeps the model and sampling fixed and changes only the **prompt**: zero-shot, few-shot,
and chain-of-thought, scored on the same task.
