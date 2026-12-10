# 09 – RAG: answer questions from my notes, with sources

## What this shows
A model only knows its training data. It has never seen your notes. RAG (retrieval-augmented generation)
fixes that without training: search the notes for the pieces closest to the question, paste them into the
prompt, and ask the model to answer from them. The notes here describe an invented workshop, so the model cannot know them.

## Run
Ollama must be running with `llama3.2:3b` and `nomic-embed-text` pulled.
```bash
uv run rag.py
```
It takes about 40 seconds. The last line is `Self-check passed.`

## What to observe
- **Summary at the bottom**: `1/7` right without notes, `6/7` with RAG. It is the same model both times.
- **The one RAG failure**, "Who has to approve a very long 3D print?": the answer (Dario) is in lines 13-17,
  but that piece is not in the `retrieved` line, so the model says "I don't know". The search failed, not the
  model. Half of that piece is about the wood shop, which pulls its vector away from 3D printing.
- **The wrong source**, student price: the answer (22) is right, but the model cites `[2]` and our check prints
  `does NOT contain the answer`. The fact was in `[1]`. A citation is also model output, so check it.
- **The wifi question**: the notes do not say, and the model answers "I don't know" instead of guessing.

## Three experiments

**1. Change `TOP_K = 3` to `TOP_K = 6`.**
The Dario piece was not in the top 3. What do you expect?
→ RAG goes from `6/7` to `7/7`. The piece was in 4th place (0.59, just behind 0.60), so now the model reads
it. More pieces give more chances to find the fact, but each one makes the prompt longer, slower and costlier.

**2. Change `TOP_K = 3` to `TOP_K = 1`.**
Now the model reads only the best piece. How many answers break?
→ Still `6/7`, because the best piece is usually enough. But look closer. For Dario it no longer says "I don't
know": it invents "the person who booked the 3D printer". For the fire question it cites `[2]`, which does not
exist. Less context did not change the score, but the failure got worse: a wrong answer that sounds sure.

**3. Change `CHUNK_WORDS = 50` to `CHUNK_WORDS = 20`.**
Smaller pieces hold less text. Does the search get better or worse?
→ Better: `7/7`, and Dario is now in 1st place (0.68). A small piece is about one thing, so its vector is sharp.
The price is 87 pieces to embed and store instead of 13. Pieces that are too small can also lose the
context around a fact, so chunk size is something you test, not guess.

## Where this appears in real AI engineering
Chat over company documents, support bots and AI search all use these four steps. Real systems store the vectors
in a database (pgvector, Qdrant), and often add keyword search and a reranker. When a RAG app gives a bad answer,
engineers first ask what you asked here: did the search miss the fact, or did the model misuse it?

## Next
Project 10 takes the small question list used here and grows it into a proper eval: a golden test set plus a model as judge.
