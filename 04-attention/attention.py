# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "matplotlib"]
# ///
"""Self-attention in numpy: every token decides which earlier tokens to look at.

1. Each word is a vector of features (is it an animal? a pronoun? a verb?).
2. Each word makes a QUERY ("what am I looking for?") and a KEY ("what am I?").
3. score = query . key. Softmax turns a row of scores into weights that sum to 1.
4. The new vector of each word = weighted average of the words it attends to.
In a real model W_q and W_k are learned. Here we write them by hand so you can read them,
then compare with random weights (what an untrained model has).
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")  # save to a file, no window needed
import matplotlib.pyplot as plt

SENTENCE = "the cat sat on the mat because it was tired"
SHARPNESS = 8.0   # how strongly a match beats a non-match; real models learn this scale
CAUSAL = True     # a token may only look at itself and earlier tokens (like GPT)
SEED = 0

FEATURES = ["animal", "thing", "pronoun", "verb", "function", "adjective"]
WORDS = {
    "the": "function", "on": "function", "because": "function",
    "cat": "animal", "dog": "animal", "mat": "thing",
    "sat": "verb", "was": "verb", "chased": "verb",
    "it": "pronoun", "tired": "adjective", "hungry": "adjective",
}
F = {name: i for i, name in enumerate(FEATURES)}
d = len(FEATURES)


def embed(words):
    # one-hot feature vectors: a toy stand-in for learned embeddings (project 02)
    X = np.zeros((len(words), d))
    for i, w in enumerate(words):
        X[i, F[WORDS[w]]] = 1.0
    return X


def softmax(x):
    x = x - x.max(axis=-1, keepdims=True)  # subtract max so exp() never overflows
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


def attention(X, Wq, Wk, Wv, causal=True):
    Q, K, V = X @ Wq, X @ Wk, X @ Wv
    scores = Q @ K.T / np.sqrt(d)  # divide by sqrt(d) so scores do not grow with vector size
    if causal:
        # -inf above the diagonal: after softmax those weights become exactly 0
        future = np.triu(np.ones_like(scores, dtype=bool), k=1)
        scores = np.where(future, -np.inf, scores)
    A = softmax(scores)            # row i = how much token i looks at each token
    return A, A @ V                # output = weighted mix of value vectors


# Hand-written weights. Wk = identity: a word's key simply says what it is.
# Wq row = "if I am this kind of word, I look for that kind of word".
Wq = np.zeros((d, d))
Wq[F["pronoun"], F["animal"]] = 1    # "it" looks for an animal it could refer to
Wq[F["verb"], F["animal"]] = 1       # a verb looks for its subject
Wq[F["adjective"], F["pronoun"]] = 1  # "tired" looks for what is tired
Wq *= SHARPNESS
Wk = np.eye(d)
Wv = np.eye(d)                       # values = the features themselves, easy to read

words = SENTENCE.split()
X = embed(words)
A, out = attention(X, Wq, Wk, Wv, CAUSAL)

rng = np.random.default_rng(SEED)
Wq_r, Wk_r = rng.normal(size=(d, d)), rng.normal(size=(d, d))  # an untrained model
A_r, _ = attention(X, Wq_r, Wk_r, Wv, CAUSAL)

# --- 1. Who does each word look at most? -----------------------------------
print(f"Sentence: {SENTENCE!r}\n")
print(f"{'token':>9} | {'designed: looks at':<22} | {'random: looks at':<22}")
print("-" * 60)
for i, w in enumerate(words):
    j, k = A[i].argmax(), A_r[i].argmax()
    print(f"{w:>9} | {words[j]:>8} ({A[i, j]:.2f}){'':8} | {words[k]:>8} ({A_r[i, k]:.2f})")

# --- 2. The full attention row for "it" ------------------------------------
it = words.index("it") if "it" in words else len(words) - 1
print(f"\nAttention weights of '{words[it]}' (row sums to {A[it].sum():.2f}):")
for j, w in enumerate(words):
    print(f"  {w:>8} {A[it, j]:.2f} {'#' * int(A[it, j] * 40)}")

# --- 3. What attention does to the vector ----------------------------------
print(f"\n'{words[it]}' vector before and after attention:")
print(f"  {'feature':>9}  before  after")
for f, b, a in zip(FEATURES, X[it], out[it]):
    print(f"  {f:>9}  {b:6.2f}  {a:5.2f}")
print(f"-> after attention '{words[it]}' mostly carries the features of what it points to.")

# --- 4. Plot -----------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
for ax, M, title in [(axes[0], A, "Designed weights"), (axes[1], A_r, "Random weights")]:
    ax.imshow(M, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(words)), words, rotation=45, ha="right")
    ax.set_yticks(range(len(words)), words)
    ax.set_xlabel("looks at (key)")
    ax.set_ylabel("token (query)")
    ax.set_title(title)
    for i in range(len(words)):
        for j in range(len(words)):
            if M[i, j] >= 0.05:
                ax.text(j, i, f"{M[i, j]:.1f}", ha="center", va="center", fontsize=7,
                        color="white" if M[i, j] > 0.5 else "black")
fig.tight_layout()
fig.savefig("attention.png", dpi=110)
print("\nSaved attention.png (left: designed, right: random). Each row sums to 1.")

# --- Self-check -------------------------------------------------------------
assert np.allclose(A.sum(axis=1), 1), "each attention row must sum to 1"
if CAUSAL:
    assert np.allclose(np.triu(A, k=1), 0), "no token may look at a future token"
if SENTENCE == "the cat sat on the mat because it was tired" and SHARPNESS >= 8:
    assert words[A[it].argmax()] == "cat", "'it' should attend most to 'cat'"
    assert out[it, F["animal"]] > 0.5, "'it' should now carry animal features"
if "--check" in sys.argv:
    print("Self-check passed.")
