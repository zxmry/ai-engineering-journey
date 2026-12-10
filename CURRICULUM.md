# AI Engineering: 16 hands-on projects

One project every 3 days. Each finished project is checked off and logged below.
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

## Log

<!-- The task appends one line per build: date, project, one-sentence result. -->
2026-11-17 01-tokenizer: byte-level BPE with 60 merges learns words like " the " and "cat " from frequency alone; 2.70 bytes/token, rare words split into many tokens.
2026-11-19 02-embeddings: PPMI + SVD word vectors (10 numbers each) learned from 20 sentences; all 4 search queries find the right document with zero shared words, where keyword search finds nothing.
2026-11-22 03-bigram-lm: character bigram table (26 x 26) learned by counting cuts test loss from 3.26 (uniform) to 1.65, perplexity 5.2, and generates word fragments like "the" and "and".
2026-11-25 04-attention: numpy self-attention with hand-written query/key weights makes "it" attend to "cat" (0.79) and take on its animal features, while random weights point "it" at "sat"; heatmap saved as attention.png.
2026-11-28 05-tiny-gpt: a 108k-parameter character GPT (2 blocks, 4 heads) trains on a 3,000-character story in about 10 seconds on CPU, cutting val loss from 3.49 to 1.45 (bigram 1.97) and writing real words like "the fox said".
2026-12-01 06-sampling: llama3.2:3b's real next-token odds after "there lived a" (' young' 73.7%) reshaped by hand-written temperature, top-k and top-p; greedy repeats one sentence, T=0.8/top-p=0.9 gives varied sensible stories, T=2.0 drifts into nonsense.
2026-12-05 07-prompting: on 10 word problems llama3.2:3b scores 0/10 zero-shot and 0/10 few-shot (answer-only examples) but 9/10 with chain-of-thought, at about 82 words and 2 seconds per answer instead of 1 word.
2026-12-07 08-structured-output: llama3.2:3b order extraction from 6 messy messages gives 0/6 usable JSON when parsed as-is (prose and code fences around it), 6/6 with validate-and-retry at 2 calls each, and 6/6 in one call with schema-constrained decoding.
2026-12-10 09-rag: on 7 questions about invented workshop notes llama3.2:3b scores 1/7 alone and 6/7 with retrieved chunks; the one miss is a search failure (the right chunk ranked 4th of 13 with top-k 3), and one right answer cites the wrong chunk.
