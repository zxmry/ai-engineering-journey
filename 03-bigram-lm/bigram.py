# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy"]
# ///
"""A bigram language model: predict the next character from the current one.

1. Count how often each character follows each other character (a 2D table).
2. Turn each row of counts into probabilities. That table IS the model.
3. Score it with loss (average surprise on text it has not seen) and generate text
   by sampling one character at a time. GPT does the same loop, with a smarter table.
"""
import numpy as np

SMOOTH = 0.1   # fake count added to every pair, so unseen pairs are not impossible
TEMP = 1.0     # sampling temperature: below 1 = safer picks, above 1 = wilder picks
SEED = 0

TEXT = """
the cat sat on the mat and the dog sat on the rug. the cat looked at the dog and
the dog looked at the cat. then the cat ran to the garden and the dog ran after it.
in the garden there was a tree, and the cat sat in the tree while the dog sat under
the tree. the sun was warm and the wind was soft. the cat fell asleep in the tree and
the dog fell asleep on the grass. when the night came the cat and the dog went home.
at home the man gave the cat some milk and gave the dog some bread. the cat drank the
milk and the dog ate the bread. then they sat by the fire and the man read a book.
the book was about a ship that sailed on the sea. the ship had a red sail and a tall
mast. the sailors sang songs at night and looked at the stars. one night a storm came
and the wind broke the mast. the sailors were afraid, but the captain was calm. he
told them to hold the ropes and wait for the morning. when the sun rose the storm was
gone and the sea was still. the sailors fixed the mast and the ship sailed home.
the man closed the book and the cat and the dog were asleep by the fire.
"""
text = " ".join(TEXT.split())          # one line, single spaces
split = int(len(text) * 0.9)
train, test = text[:split], text[split:]  # test = text the model never counted

chars = sorted(set(text))
V = len(chars)
idx = {c: i for i, c in enumerate(chars)}


def fit(data, smooth):
    """Count pairs (a -> b) and normalise each row to probabilities."""
    counts = np.full((V, V), smooth)
    for a, b in zip(data, data[1:]):
        counts[idx[a], idx[b]] += 1
    # Each row sums to 1: "given a, how likely is each next character b"
    return counts / counts.sum(axis=1, keepdims=True)


def loss(P, data):
    """Average negative log-probability of each true next character (in nats).
    Lower = less surprised. This is the exact number LLM training pushes down."""
    with np.errstate(divide="ignore"):  # log(0) = -inf is the honest answer for SMOOTH=0
        logp = [np.log(P[idx[a], idx[b]]) for a, b in zip(data, data[1:])]
    return -float(np.mean(logp))


def generate(P, start, n, rng, temp=TEMP):
    out = start
    for _ in range(n):
        p = P[idx[out[-1]]] ** (1 / temp)   # temperature reshapes the row...
        p = p / p.sum()                      # ...then renormalise to sum to 1
        out += chars[rng.choice(V, p=p)]     # the model only ever sees the LAST char
    return out


P = fit(train, SMOOTH)
uniform = np.full((V, V), 1 / V)            # "know nothing" model: every char equally likely

print(f"Text: {len(text)} chars, vocabulary {V} chars, train {len(train)}, test {len(test)}")
print(f"The whole model is a {V} x {V} table = {V * V} numbers.\n")

print("Top 5 next characters (the model's prediction):")
for c in ["t", "h", "w", " "]:
    row = P[idx[c]]
    top = np.argsort(row)[::-1][:5]
    pretty = "  ".join(f"{chars[j]!r} {row[j]:.2f}" for j in top)
    print(f"  after {c!r:5} -> {pretty}")

print("\nLoss (average surprise per character, lower is better):")
print(f"  {'model':<10}{'train':>8}{'test':>8}")
print(f"  {'uniform':<10}{loss(uniform, train):>8.3f}{loss(uniform, test):>8.3f}   (= log {V})")
print(f"  {'bigram':<10}{loss(P, train):>8.3f}{loss(P, test):>8.3f}")
print(f"  perplexity on test: {np.exp(loss(P, test)):.1f} "
      f"(like choosing among this many chars, down from {V})")

rng = np.random.default_rng(SEED)
print("\nGenerated text, 80 characters each, starting from 't':")
print(f"  uniform: {generate(uniform, 't', 80, rng)!r}")
for s in range(3):
    print(f"  bigram:  {generate(P, 't', 80, rng)!r}")

# Self-check: the table is a real probability table and it beats knowing nothing.
assert np.allclose(P.sum(axis=1), 1), "each row must sum to 1"
assert loss(P, train) < loss(uniform, train), "bigram must beat uniform on train"
assert P[idx["t"], idx["h"]] == P[idx["t"]].max(), "'h' should be the top guess after 't'"
print("\nSelf-check passed.")
