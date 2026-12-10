# AI Engineering: 16 hands-on projects

One project every 3 days. Each finished project is checked off below.
Each project folder has one Python file and a README with 3 experiments. Do the experiments: that is where the learning is.

Run any project with `uv run <file>.py` (dependencies are declared inside the file).

## Fundamentals

- [x] 01-tokenizer — BPE tokenizer from scratch. Shows: text becomes tokens; token count differs from word count.
- [x] 02-embeddings — Semantic search over sentences. Shows: meaning as vectors, cosine similarity.
- [x] 03-bigram-lm — Bigram language model. Shows: next-token prediction is the whole game.
- [x] 04-attention — Self-attention in numpy with a weight plot. Shows: how tokens look at each other.
- [x] 05-tiny-gpt — Tiny GPT trained on a small text. Shows: a full transformer trains end to end on a laptop.
- [x] 06-sampling — Sampling playground. Shows: temperature, top-k, top-p change output. (Ollama)

## Using LLMs (Ollama)

- [x] 07-prompting — Zero-shot vs few-shot vs chain-of-thought on one task, scored.
- [x] 08-structured-output — JSON extraction with schema validation and retry.
- [x] 09-rag — RAG over local notes: chunk, embed, retrieve, answer with sources.
- [ ] 10-evals — Golden test set plus LLM-as-judge. Shows: measure, not vibes.
- [ ] 11-tool-calling — Model calls Python functions.
- [ ] 12-agent-loop — Think, act, observe loop without a framework.

## Adapting and shipping

- [ ] 13-lora — LoRA fine-tune of a small model. Shows: a small trained adapter changes behaviour.
- [ ] 14-quantization — Size and speed against quality.
- [ ] 15-prompt-injection — Injection attack and defense. Shows: untrusted text is dangerous.
- [ ] 16-serving — FastAPI with streaming, caching, latency and cost logging.
