# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Prompting: same model, same questions, three ways of asking. Which one scores best?

1. Zero-shot: just ask, and demand only the number.
2. Few-shot: show three solved examples first (question -> number), then ask.
3. Chain-of-thought: ask the model to work step by step before giving the number.
Every answer is checked against the true number, so we get a score, not a feeling.
"""
import json, re, sys, time, urllib.request

MODEL = "llama3.2:3b"
URL = "http://localhost:11434/api/chat"

# Multi-step word problems. A small model often blurts a wrong number if it cannot "think" first.
QUESTIONS = [
    ("A shop sells pens at 3 dollars each. Ana buys 4 pens and pays with a 20 dollar bill. How much change does she get?", 8),
    ("A train has 6 cars. Each car has 12 seats. 17 seats are empty. How many people are sitting?", 55),
    ("Tom reads 15 pages a day. His book has 200 pages. He has already read 80 pages. How many more days until he finishes?", 8),
    ("A farmer has 3 fields with 24 apple trees each. He cuts down 9 trees. How many trees are left?", 63),
    ("A box holds 8 eggs. How many boxes are needed for 50 eggs?", 7),
    ("Sara is 3 times as old as her son. Her son is 9. How old will Sara be in 5 years?", 32),
    ("A recipe needs 250 grams of flour for 10 cookies. How many grams for 36 cookies?", 900),
    ("Lia saves 7 dollars every week. After 6 weeks she spends 15 dollars. How much does she have left?", 27),
    ("A bus leaves at 9:40 and the trip takes 85 minutes. At what minute past 11 does it arrive?", 5),
    ("There are 5 shelves with 18 books each. 4 shelves get 6 more books each. How many books in total?", 114),
]

# Solved examples for few-shot. They teach the FORMAT (one number) but show no reasoning.
EXAMPLES = [
    ("A bag has 5 red and 7 blue marbles. 3 are taken out. How many are left?", 9),
    ("Ben has 4 packs of 6 cards. He gives away 10 cards. How many does he keep?", 14),
    ("A car uses 6 liters per 100 km. How many liters for 250 km?", 15),
]

ZERO_SHOT = "Answer with only the final number, nothing else.\n\nQuestion: {q}"
CHAIN_OF_THOUGHT = ("Solve the problem step by step. Write each small calculation on its own line. "
                    "At the end, write 'Answer: ' followed by only the number.\n\nQuestion: {q}")


def chat(messages):
    """One call to Ollama. temperature=0 and a fixed seed so every run gives the same scores:
    the only thing changing between strategies is the prompt."""
    body = {"model": MODEL, "messages": messages, "stream": False,
            "options": {"temperature": 0, "seed": 42, "num_predict": 300}}
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())["message"]["content"]


def zero_shot(q):
    return chat([{"role": "user", "content": ZERO_SHOT.format(q=q)}])


def few_shot(q):
    # Examples go in as fake earlier turns of the conversation: the model copies the pattern it sees.
    msgs = []
    for ex_q, ex_a in EXAMPLES:
        msgs += [{"role": "user", "content": ZERO_SHOT.format(q=ex_q)},
                 {"role": "assistant", "content": str(ex_a)}]
    return chat(msgs + [{"role": "user", "content": ZERO_SHOT.format(q=q)}])


def chain_of_thought(q):
    return chat([{"role": "user", "content": CHAIN_OF_THOUGHT.format(q=q)}])


def extract_number(text):
    """Pull the final answer out of free text. Prefer the number after 'Answer:', else take the
    last number in the reply. Scoring needs a fixed rule, or we are grading by eye."""
    text = text.replace(",", "")
    m = re.search(r"answer\s*[:=]?\s*\**\s*\$?(-?\d+(?:\.\d+)?)", text, re.IGNORECASE)
    nums = [m.group(1)] if m else re.findall(r"-?\d+(?:\.\d+)?", text)
    return float(nums[-1]) if nums else None


STRATEGIES = {"zero-shot": zero_shot, "few-shot": few_shot, "chain-of-thought": chain_of_thought}


def main():
    # Self-check: the scorer must be right, or every score below is meaningless.
    assert extract_number("42") == 42
    assert extract_number("3 x 4 = 12\n20 - 12 = 8\nAnswer: 8") == 8
    assert extract_number("Answer: **1,200**") == 1200
    assert extract_number("I don't know") is None

    results = {name: [] for name in STRATEGIES}   # per strategy: list of (got, correct?)
    timing = {name: 0.0 for name in STRATEGIES}
    lengths = {name: 0 for name in STRATEGIES}
    sample_cot = None
    for i, (q, truth) in enumerate(QUESTIONS, 1):
        for name, fn in STRATEGIES.items():
            t0 = time.time()
            reply = fn(q)
            timing[name] += time.time() - t0
            lengths[name] += len(reply.split())
            got = extract_number(reply)
            results[name].append((got, got == truth))
            if name == "chain-of-thought" and sample_cot is None and not results["zero-shot"][-1][1]:
                sample_cot = (q, truth, results["zero-shot"][-1][0], reply)   # a question zero-shot missed
        print(f"  question {i}/{len(QUESTIONS)} done", file=sys.stderr)

    print("\nPer question (got / ✓ or ✗):\n")
    print(f"{'#':>2}  {'truth':>6}  " + "  ".join(f"{n:>17}" for n in STRATEGIES))
    for i, (_, truth) in enumerate(QUESTIONS):
        cells = []
        for name in STRATEGIES:
            got, ok = results[name][i]
            shown = "none" if got is None else f"{got:g}"
            cells.append(f"{shown + (' ✓' if ok else ' ✗'):>17}")
        print(f"{i + 1:>2}  {truth:>6}  " + "  ".join(cells))

    print(f"\n{'strategy':<18}{'score':>8}{'avg words':>11}{'avg secs':>10}")
    scores = {}
    for name in STRATEGIES:
        scores[name] = sum(ok for _, ok in results[name])
        n = len(QUESTIONS)
        print(f"{name:<18}{scores[name]:>5}/{n}{lengths[name] / n:>11.0f}{timing[name] / n:>10.1f}")

    if sample_cot:
        q, truth, zs, reply = sample_cot
        print(f"\nOne question zero-shot got wrong ({zs:g} instead of {truth}):\n  {q}")
        print("Chain-of-thought reply:\n  " + reply.strip().replace("\n", "\n  "))

    # The point of the project: thinking out loud should not make the model worse.
    assert scores["chain-of-thought"] >= scores["zero-shot"], "expected CoT to score at least as well as zero-shot"
    print("\nSelf-check passed.")


if __name__ == "__main__":
    main()
