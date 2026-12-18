# 11 – Tool calling

## What this shows
A language model cannot do exact math or read your database. With tool calling, we tell the model which
Python functions exist (name, description, argument types). The model does not run them: it only answers
with a request like `multiply({"a": 4817, "b": 2963})`. Our code runs the real function and sends the result
back as a new message, and the model writes the final answer from it.

## Run
Ollama must be running with `llama3.2:3b` pulled.
```bash
uv run tool_calling.py
```
It takes about 10 seconds. The last line is `Self-check passed.`

## What to observe
- **[1] and [2]**: alone, the model says `14,272,511` (wrong by 260) and gets lost counting days. With tools,
  the `-> model asks:` line shows the exact request it wrote, and `<- Python returns:` the exact answer.
- **[3]**: alone, the model cannot know the order. With the tool it asks `order_status({"order_id": "A-1042"})`,
  gets data it has never seen, and answers "shipped".
- **[4]**: the capital of France needs no tool, but the model still calls `order_status("Paris-1000")`.
  Small models over-use tools. It still answers right, because the error text is harmless here.
- **Score**: `1/4` without tools, `4/4` with tools.
- In the code, look at `TOOLS`: it is just a JSON description. That, plus the `tools` field in `chat()`, is all
  the model ever sees. `run_tool()` refuses names it does not know, because the model can invent them.

## Three experiments

**1. In `QUESTIONS`, change the France line to `("What is 1234 plus 5678?", "6912")`.**
There is no `add` tool. What do you expect?
→ Alone, the model gets it right: `6912`. With tools, it calls `multiply(1234, 5678)` and confidently answers
`7006652`. The model trusts whatever a tool returns, even the wrong tool. Giving tools can make answers worse.

**2. In `answer_with_tools()`, change the last line to `return chat(messages)["content"], log` (no `TOOLS`).**
The tool result is still in the messages. Will the model use it?
→ No. On [3] it says "I don't have real-time access" and the score drops to `3/4`. Without the `tools` field,
Ollama formats the conversation in a way where this model does not see the tool message as data it got.
Tool calling is a prompt format, not magic: send it the way the model was trained on.

**3. Change the `multiply` description from `"Multiply two numbers exactly."` to `"Add two numbers."`.**
Will the model stop using it for "4817 times 2963"?
→ No, it still calls `multiply` and gets `4/4`. The tool name says more to the model than the description.
Choose clear names: they are part of your prompt.

## Where this appears in real AI engineering
Every assistant that searches the web, reads files, books meetings or runs code uses this exact pattern:
a JSON schema for each tool, a request from the model, your code running it. The big hosted APIs and Ollama
all use almost the same message format. Validating the tool name and arguments is the safety boundary.

## Next
Project 12 puts this in a loop: the model keeps calling tools and reading results until it decides it is done.
