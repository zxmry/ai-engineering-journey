# 10 – Evals

## What this shows
"The new prompt feels better" is a vibe. An eval is a fixed list of questions with known right answers
(a golden test set) plus a grader that turns each answer into pass or fail. This project scores two prompt
versions of a bookshop helpbot with two graders, a simple rule check and an LLM-as-judge, and then tests
the graders themselves on answers whose labels we wrote by hand.

## Run
Ollama must be running with `llama3.2:3b` pulled.
```bash
uv run evals.py
```
It takes about 40 seconds. The last line is `Self-check passed.`

## What to observe
- **Score**: v1 (friendly) `7/8` on the rule check, v2 (strict, "one or two sentences") `6/8`. The strict
  prompt looks safer but is worse. Row 1 shows why: v2 says "No, you can only return a book within 30 days"
  to someone who bought it 2 weeks ago. A short answer left no room to reason. Only the eval shows this.
- **Row 7**: v2 wins here. It says "I don't know", while v1 invents "We don't carry e-readers".
  A new version can fix one case and break two others. You only see that if you test all of them.
- **Disagreements**: the judge fails `'$5.'` and `"I don't know."` for being "incomplete", and its reason
  for v1 #4 claims the answer says gift cards *can* be swapped for cash (it says they *cannot*).
- **Grader test table**: the judge fails every wrong answer (`8/8`) but passes only `2/8` short correct ones.
  This 3B judge is biased against short answers. If you had trusted it, you would pick the wrong version
  for the wrong reasons. The rule check scores `8/8` and `8/8` on the same test.

## Three experiments

**1. Change `JUDGE_MODEL = "llama3.2:3b"` to `JUDGE_MODEL = "qwen3.5:4b"`.**
Does a slightly bigger judge fix the bias? What do you expect?
→ Correct answers passed goes from `2/8` to `7/8`, and wrong answers failed stays `8/8`. Now `'$5.'` and
`"I don't know."` pass. The judge model matters a lot, which is why real teams use a strong model as the judge.
It also gets slower: about 1 minute instead of 40 seconds.

**2. Add the line `A short answer is fine if it has the key facts.` to the `JUDGE` prompt.**
Can you fix the judge with words instead of a bigger model?
→ Partly. Correct answers passed goes from `2/8` to `4/8`, and the judge now correctly fails v2 #5.
But `'$5.'` and `"6pm."` still fail. A judge prompt needs its own eval, like any other prompt.

**3. In `GOLDEN`, change row 1's key facts from `[("refund", "yes")]` to `[("30 days",)]`.**
"30 days" is in every right answer, so it seems like a fine check. What happens?
→ v2's wrong answer ("No, ... within 30 days") now gets a `pass`, and the self-check fails because the short
correct answer "Yes, that's a full refund." does not say "30 days". A rule check only matches words, not
meaning. The hand-labelled answers caught the broken rule before it could give you a wrong score.

## Where this appears in real AI engineering
Every serious LLM team keeps a golden set and runs it on each prompt or model change, like unit tests for
behaviour. Tools like OpenAI Evals, promptfoo and LangSmith do what this file does. Cheap exact checks
come first, an LLM judge handles answers that are free text, and a few human labels keep the judge honest.

## Next
Project 11 gives the model tools: it asks to call Python functions, and our code runs them and returns the result.
