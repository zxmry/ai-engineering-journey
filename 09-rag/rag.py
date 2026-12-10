# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy"]
# ///
"""RAG: let a model answer questions about notes it has never seen, and show its sources.

1. chunk:    cut notes.md into small overlapping pieces
2. embed:    turn every piece into a vector (nomic-embed-text)
3. retrieve: embed the question, take the TOP_K closest pieces
4. answer:   paste those pieces into the prompt and ask llama3.2:3b to answer from them only
"""
import json, re, urllib.request
from pathlib import Path
import numpy as np

CHUNK_WORDS = 50   # size of one piece
OVERLAP = 15       # words shared with the previous piece, so a fact on a border is not cut in half
TOP_K = 3          # how many pieces the model gets to read

# (question, text that must be in a right answer). None = the notes do not say, so it should refuse.
QUESTIONS = [
    ("What is the name of the laser cutter?", "beatrix"),
    ("How much does a student pay per month?", "22"),
    ("Where do I throw away a dead battery?", "red"),
    ("How thick can acrylic be for the laser?", "8 mm"),
    ("Where do we gather if there is a fire?", "bakery"),
    ("Who has to approve a very long 3D print?", "dario"),
    ("What is the wifi password?", None),
]

PROMPT = """Answer the question using only the notes below. Use one short sentence.
End with the number of the note you used, like [2].
If the notes do not contain the answer, reply exactly: I don't know.

{notes}

Question: {q}"""


def ollama(path, body):
    req = urllib.request.Request("http://localhost:11434/api/" + path, json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=120).read())


def ask(prompt):
    # temperature=0 so every run gives the same table
    return ollama("chat", {"model": "llama3.2:3b", "stream": False,
                           "messages": [{"role": "user", "content": prompt}],
                           "options": {"temperature": 0, "seed": 42, "num_predict": 80}
                           })["message"]["content"].strip().replace("\n", " ")


def chunk(text, size, overlap):
    """Slide a window over the words. Keep line numbers: without them we could not cite a source."""
    words = [(w, n) for n, line in enumerate(text.splitlines(), 1) for w in line.split()]
    chunks = []
    for start in range(0, len(words), size - overlap):
        part = words[start:start + size]
        chunks.append({"text": " ".join(w for w, _ in part), "lines": (part[0][1], part[-1][1])})
        if start + size >= len(words):
            break
    return chunks


def embed(texts, kind):
    # nomic-embed-text was trained with these prefixes: a question and its answer are different kinds of text.
    out = ollama("embed", {"model": "nomic-embed-text", "input": [f"search_{kind}: {t}" for t in texts]})
    v = np.array(out["embeddings"])
    return v / np.linalg.norm(v, axis=1, keepdims=True)   # length 1, so a dot product is cosine similarity


def retrieve(question, vectors, k):
    scores = vectors @ embed([question], "query")[0]
    return [(int(i), float(scores[i])) for i in np.argsort(-scores)[:k]]


def has(text, truth):
    """Whole-word match, so '8' is not found inside '38'."""
    return re.search(rf"\b{re.escape(truth)}\b", text.lower()) is not None


def refused(answer):
    # Saying "I don't have access to that" is as honest as "I don't know".
    return re.search(r"don't (know|have)|can't provide", answer.lower().replace("’", "'")) is not None


def is_right(answer, truth):
    return refused(answer) if truth is None else has(answer, truth)


def main():
    # Self-check: chunking must not lose words, and neighbours must share the overlap.
    demo = chunk("a b c d\ne f g", 4, 1)
    assert [c["text"] for c in demo] == ["a b c d", "d e f g"] and demo[1]["lines"] == (1, 2)
    assert has("costs 8 mm", "8") and not has("costs 38", "8")

    chunks = chunk((Path(__file__).parent / "notes.md").read_text(), CHUNK_WORDS, OVERLAP)
    vectors = embed([c["text"] for c in chunks], "document")   # done once; a vector database stores this
    print(f"notes.md -> {len(chunks)} chunks of up to {CHUNK_WORDS} words -> vectors {vectors.shape}\n")

    alone_ok = rag_ok = found_ok = 0
    for q, truth in QUESTIONS:
        hits = retrieve(q, vectors, TOP_K)
        notes = "\n\n".join(f"[{n}] {chunks[i]['text']}" for n, (i, _) in enumerate(hits, 1))
        alone = ask(q + " Answer in one short sentence.")   # same model, no notes
        answer = ask(PROMPT.format(notes=notes, q=q))

        # Two separate questions: did search FIND the fact, and did the model USE it?
        found = truth is not None and has(notes, truth)
        found_ok += found
        alone_ok += is_right(alone, truth)
        rag_ok += is_right(answer, truth)

        print(f"Q: {q}")
        print(f"   no notes  {'ok   ' if is_right(alone, truth) else 'WRONG'} {alone}")
        print(f"   with RAG  {'ok   ' if is_right(answer, truth) else 'WRONG'} {answer}")
        print("   retrieved " + ", ".join(
            f"[{n}] lines {chunks[i]['lines'][0]}-{chunks[i]['lines'][1]} ({s:.2f})"
            for n, (i, s) in enumerate(hits, 1)))
        # The model only writes a number. Our code turns it into a real place in the file, and checks it.
        cited = [] if refused(answer) else sorted({int(m) for m in re.findall(r"\[(\d+)\]", answer)})
        for n in cited:
            if not 1 <= n <= len(hits):
                print(f"   source    [{n}] does not exist: the model invented it")
                continue
            c = chunks[hits[n - 1][0]]
            verdict = "contains the answer" if truth and has(c["text"], truth) else "does NOT contain the answer"
            print(f"   source    [{n}] = notes.md lines {c['lines'][0]}-{c['lines'][1]}, {verdict}")
        print()

    n, answerable = len(QUESTIONS), sum(t is not None for _, t in QUESTIONS)
    print(f"right answers without notes: {alone_ok}/{n}")
    print(f"right answers with RAG:      {rag_ok}/{n}")
    print(f"search found the fact:       {found_ok}/{answerable} (the last question has no answer in the notes)")
    assert rag_ok > alone_ok, "RAG should beat the model alone"
    print("\nSelf-check passed.")


if __name__ == "__main__":
    main()
