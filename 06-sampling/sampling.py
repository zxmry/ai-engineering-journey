# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy"]
# ///
"""Sampling playground: the model gives scores, YOU decide how to pick the next token.

1. Ask a real model (llama3.2:3b in Ollama) for its top 20 next-token candidates and their log-probs.
2. Reshape that distribution with temperature, top-k and top-p, written by hand in numpy.
3. Let Ollama generate full sentences with the same knobs, to see the effect on real text.
"""
import json, sys, urllib.request
import numpy as np

MODEL = "llama3.2:3b"
PROMPT = "Once upon a time, in a small village, there lived a"
TOP_N = 20          # how many candidates Ollama returns (the rest of the vocabulary is ignored)
N_DRAWS = 1000      # how many times we sample from each setting to count the variety
URL = "http://localhost:11434/api/generate"


def ollama(prompt, **options):
    """One call to Ollama's HTTP API. raw=True: no chat template, the model just continues the text."""
    body = {"model": MODEL, "prompt": prompt, "raw": True, "stream": False,
            "logprobs": True, "top_logprobs": TOP_N, "options": options}
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())


def next_token_scores(prompt):
    """The model's top candidates for the very next token. A log-prob works as a logit here,
    because softmax ignores a constant shift."""
    out = ollama(prompt, num_predict=1, temperature=0)
    cands = out["logprobs"][0]["top_logprobs"]
    return [c["token"] for c in cands], np.array([c["logprob"] for c in cands])


def softmax(x):
    e = np.exp(x - x.max())        # subtract the max so exp() never overflows
    return e / e.sum()


def shape(logits, temperature=1.0, top_k=None, top_p=None):
    """Turn raw scores into the probabilities we actually sample from."""
    if temperature == 0:            # temperature 0 = greedy: always the single best token
        p = np.zeros_like(logits); p[np.argmax(logits)] = 1.0
        return p
    p = softmax(logits / temperature)   # T < 1 sharpens the gaps, T > 1 flattens them
    if top_k is not None:               # keep only the k most likely tokens
        p[np.argsort(p)[::-1][top_k:]] = 0
    if top_p is not None:               # keep the smallest set whose probability adds up to top_p
        order = np.argsort(p)[::-1]
        cum = np.cumsum(p[order])
        keep = np.searchsorted(cum, top_p) + 1   # +1 includes the token that crosses the line
        p[order[keep:]] = 0
    return p / p.sum()                  # renormalize: the survivors share all the probability


SETTINGS = {                            # name -> arguments for shape()
    "T=0 (greedy)": dict(temperature=0),
    "T=0.5": dict(temperature=0.5),
    "T=1.0": dict(temperature=1.0),
    "T=2.0": dict(temperature=2.0),
    "top-k=3": dict(top_k=3),
    "top-p=0.5": dict(top_p=0.5),
}


def self_check():
    logits = np.array([2.0, 1.0, 0.5, -1.0, -3.0])
    assert shape(logits, temperature=0).argmax() == 0 and shape(logits, temperature=0).max() == 1
    assert np.isclose(shape(logits, temperature=1.0), softmax(logits)).all()
    assert (shape(logits, top_k=2) > 0).sum() == 2
    assert shape(logits, temperature=0.1)[0] > shape(logits)[0] > shape(logits, temperature=5)[0]
    p = shape(logits, top_p=0.5)        # the top token alone has ~0.56 probability, already > 0.5
    assert (p > 0).sum() == 1 and np.isclose(p.sum(), 1)


if __name__ == "__main__":
    self_check()                        # the samplers are checked on toy numbers before any model call
    try:
        tokens, logits = next_token_scores(PROMPT)
    except OSError as e:
        sys.exit(f"Could not reach Ollama at {URL} ({e}). Start Ollama and run: ollama pull {MODEL}")

    print(f'Prompt: "{PROMPT} ..."\n')
    print(f"1) Probability of each candidate next token under each setting (first 10 of {TOP_N} shown):\n")
    probs = {name: shape(logits, **kw) for name, kw in SETTINGS.items()}
    print(f"{'token':<12}" + "".join(f"{n:>14}" for n in SETTINGS))
    for i in range(10):
        print(f"{tokens[i]!r:<12}" + "".join(f"{probs[n][i]:>14.1%}" for n in SETTINGS))

    print(f"\n2) Draw {N_DRAWS} next tokens from each setting with our own sampler:\n")
    rng = np.random.default_rng(0)
    print(f"{'setting':<14}{'distinct':>9}{'top token share':>17}   most common draws")
    for name, p in probs.items():
        draws = rng.choice(len(tokens), size=N_DRAWS, p=p)
        counts = np.bincount(draws, minlength=len(tokens))
        common = ", ".join(repr(tokens[j]) for j in np.argsort(counts)[::-1][:4] if counts[j])
        print(f"{name:<14}{(counts > 0).sum():>9}{counts.max() / N_DRAWS:>17.0%}   {common}")
    assert (np.bincount(rng.choice(len(tokens), 50, p=probs["T=0 (greedy)"])) > 0).sum() == 1

    print("\n3) Ollama writes the continuation with the same knobs (3 seeds each):\n")
    for name, opts in [("T=0", dict(temperature=0)), ("T=0.8, top-p=0.9", dict(temperature=0.8, top_p=0.9)),
                       ("T=2.0", dict(temperature=2.0, top_k=100, top_p=1.0))]:
        print(f"[{name}]")
        for seed in (1, 2, 3):
            text = ollama(PROMPT, num_predict=18, seed=seed, **opts)["response"]
            print("  ..." + " ".join(text.split()))   # join on spaces so newlines do not break the table
        print()
    print("Self-check passed.")
