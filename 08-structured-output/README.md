# 08 – Structured output

## What this shows
Code cannot read "Here is your JSON:" followed by a friendly note. It needs an exact shape: these keys,
these types, this date format. This project turns 6 messy customer messages into order JSON in three ways
(hope, validate and retry, constrained decoding) and counts how many replies a program could actually use.

## Run
Ollama must be running with `llama3.2:3b` pulled.
```bash
uv run structured_output.py
```
It takes about 40 seconds. The last line is `Self-check passed.`

## What to observe
- **plain column**: `BROKEN` on all 6. The data inside the reply is right, but the model wraps it in
  "Here is the order extracted as JSON..." and a code fence, then adds a note at the end. `json.loads`
  fails at char 0. The printed example at the bottom shows exactly this.
- **retry column**: `valid, correct (2 tries)` everywhere. The validator's error ("reply with only the
  JSON object") goes back to the model as a new message, and the second answer is clean.
- **summary table**: retry and constrained both reach `6/6`, but retry needs `12` model calls and
  constrained needs `6`. Constrained decoding gets it right on the first try because the server only lets
  the model pick tokens that keep the JSON valid.
- **`validate()`**: this is the referee. `json.loads` checks syntax. The type checks and the date regex
  check that the data means what our code expects.

## Three experiments

**1. In `PROMPT`, add `Reply with only the JSON, no other text.` at the end of the key list.**
Is the plain mode's problem the model, or the prompt?
→ plain goes from `0/6` to `6/6`. One sentence fixes it. Retry needs only 6 calls now, because nothing
fails. Clear instructions are the cheapest fix. Keep validation anyway: one new input can break it again.

**2. Replace the whole `PROMPT` with `"Extract the order from the message below as JSON.\n\nMessage: {msg}"`.**
The model no longer hears the key names or the date format. Which mode survives?
→ plain `0/6`, retry `2/6`, constrained `4/6`. The schema still forces the right keys and types. But the
two failures are `"delivery_date": "January 14th 2027"` and `"before Christmas Eve 2026"`. A schema
says "string", not "a date in YYYY-MM-DD". Constraints fix the shape; the prompt and the validator still
carry the meaning.

**3. In `chat()`, change `"num_predict": 300` to `"num_predict": 40`.**
Can constrained decoding still promise valid JSON?
→ Every mode drops to `0/6`, even with 3 retries. The reply is cut off in the middle of the object, so
there is no closing `}`. Constraints only decide *which* tokens are allowed. They cannot add tokens past
the limit.

## Where this appears in real AI engineering
Every app that puts LLM output into a database, an API call or a UI needs this. OpenAI "structured
outputs", Anthropic tool use, Ollama `format` and libraries like Outlines all use constrained decoding.
Pydantic or JSON Schema validators do what `validate()` does here, and "send the error back and retry"
is the standard fallback (the Instructor library is built on it).

## Next
Project 09 uses the model with your own data: RAG chunks notes, embeds them, retrieves the best ones and
answers with sources.
