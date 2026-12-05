# 07 – Prompting

## What this shows
The same model, with the same settings, on the same 10 word problems, asked in three ways.
The only thing that changes is the prompt, and the score goes from **0/10 to 9/10**.
A model writes one token at a time, so text it writes *before* the answer is extra working memory.
If you force it to answer right away, it has nowhere to do the math.

## Run
Ollama must be running with `llama3.2:3b` pulled.
```bash
uv run prompting.py
```
It takes about 25 seconds. The last line is `Self-check passed.`

## What to observe
- **Per-question table**: zero-shot answers like `16` for question 1 (the true answer is `8`).
  The model saw "4 pens" and "20 dollars" and guessed. Chain-of-thought gets `8 ✓`.
- **Few-shot column**: also `0/10`. The three examples taught the model the *format* (reply with one
  number), but they had no reasoning in them, so the model copied the habit of skipping the reasoning.
- **Summary table**: `chain-of-thought 9/10`, with about `82` words and `2.0` seconds per answer, against
  `1` word and `0.3` seconds for zero-shot. Better answers cost more tokens and more time.
- **The printed reply** at the end: `3 x 4 = 12`, then `20 - 12 = 8`, then `Answer: 8`. Each line is
  easy on its own. The model only fails when it has to do all the steps silently in one token.
- **Question 9** (the bus clock) fails in every column. Chain-of-thought helps a lot, but it does not fix
  everything. Time math (60 minutes, not 100) still trips up a 3B model.

## Three experiments

**1. In `ZERO_SHOT`, change `Answer with only the final number, nothing else.` to `Answer the question.`**
If you stop forbidding words, will zero-shot get better?
→ Zero-shot rises from `0/10` to `6/10`, and its average length goes from 1 word to about 77. The
model starts to explain on its own. The "only the number" rule was the thing hurting it. Strict
output formats and good reasoning compete with each other. Project 08 shows how to get both.

**2. In `chat()`, change `"num_predict": 300` to `"num_predict": 40`.**
What happens to chain-of-thought when the reply is cut short?
→ Chain-of-thought drops from `9/10` to `0/10`. The model gets cut off in the middle of its reasoning,
before it writes `Answer:`, so the scorer grabs a random number from an unfinished step. Reasoning needs
a token budget. A too-small `max_tokens` is a common real bug.

**3. In `chat()`, change `"temperature": 0, "seed": 42` to `"temperature": 1.0`.**
Which strategy will be thrown off most by random sampling?
→ Zero-shot answers jump around between runs (`36` becomes `60`, `10` becomes `102`). Chain-of-thought
still scores `9/10`. Each small step is easy, so random picks rarely break it. When the model guesses
in one token, randomness changes the guess.

## Where this appears in real AI engineering
"Think step by step, then give the answer in a fixed format" is one of the most common production
prompt patterns. Reasoning models (o1, DeepSeek-R1, Qwen3 "thinking") are trained to do this by
default. Few-shot examples are still widely used, but they teach exactly what they show. If you want
reasoning, your examples must contain reasoning. Always score prompts on a fixed test set, as here,
instead of judging by eye.

## Next
Project 08 wants machine-readable answers: JSON that matches a schema, with validation and a retry
when the model gets the format wrong.
