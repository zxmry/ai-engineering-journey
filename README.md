# AI Engineering Journey

I am learning AI engineering by building things myself, one small project at a time.
Each project explains one idea: how tokenizers, embeddings, attention, RAG, agents and other parts of
modern AI work. Each one is small enough to read in a few minutes and run on a laptop.

**Rules I follow for every project**
- One Python file, under 150 lines, and no frameworks. You can see how the idea works in the code.
- Runs with one command and finishes in under 5 minutes on a normal laptop (no GPU, no API keys).
- A README that explains what to look for and suggests 3 small experiments to try.

## Progress

| # | Project | What it shows | Status |
|---|---------|---------------|--------|
| 01 | [Tokenizer](01-tokenizer/) | Text becomes tokens; token count is not word count | ✅ Done |
| 02 | [Embeddings](02-embeddings/) | Meaning as vectors, cosine similarity | ✅ Done |
| 03 | [Bigram LM](03-bigram-lm/) | Next-token prediction is the whole game | ✅ Done |
| 04 | [Attention](04-attention/) | How tokens look at each other | ✅ Done |
| 05 | [Tiny GPT](05-tiny-gpt/) | A full transformer trained on a laptop | ✅ Done |
| 06 | [Sampling](06-sampling/) | Temperature, top-k, top-p | ✅ Done |
| 07 | [Prompting](07-prompting/) | Zero-shot vs few-shot vs chain-of-thought, scored | ✅ Done |
| 08 | [Structured output](08-structured-output/) | JSON extraction with validation and retry | ✅ Done |
| 09 | [RAG](09-rag/) | Answer questions from my notes, with sources | ✅ Done |
| 10 | [Evals](10-evals/) | Golden test set and LLM-as-judge | ✅ Done |
| 11 | [Tool calling](11-tool-calling/) | The model calls Python functions | ✅ Done |
| 12 | Agent loop | Think, act, observe, with no framework | ⏳ Next |
| 13 | LoRA | A small trained adapter changes behaviour | ⬜ |
| 14 | Quantization | Size and speed against quality | ⬜ |
| 15 | Prompt injection | Attack and defense | ⬜ |
| 16 | Serving | API with streaming, caching and cost logging | ⬜ |

The full plan and a dated log are in [CURRICULUM.md](CURRICULUM.md).

## Run any project

You need [uv](https://docs.astral.sh/uv/). Each file lists its own dependencies, so you do not need to set anything up.

```bash
cd 01-tokenizer
uv run tokenizer.py
```

Projects 06 to 16 use a local model through [Ollama](https://ollama.com) (free, runs offline):

```bash
ollama pull llama3.2:3b
ollama pull nomic-embed-text
```

## Stack
Python, numpy, PyTorch (only where needed), Ollama.
