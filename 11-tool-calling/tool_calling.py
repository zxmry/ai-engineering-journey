# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Tool calling: the model asks for a Python function, our code runs it, the model uses the result.

The model never runs code. It only writes a request like {"name": "multiply", "arguments": {...}}.
We run the real function and send the result back as a new message.
"""
import json, time, urllib.request
from datetime import date

MODEL = "llama3.2:3b"
URL = "http://localhost:11434/api/chat"


# --- 1. Plain Python functions. The model can't do these well on its own. ---
def multiply(a, b):
    return a * b  # exact math: models guess digits, Python does not

def days_between(start, end):
    return (date.fromisoformat(end) - date.fromisoformat(start)).days  # calendars are easy for code, hard for a model

ORDERS = {"A-1042": "shipped on 2026-12-15, arrives 2026-12-19", "A-1043": "waiting for payment"}

def order_status(order_id):
    return ORDERS.get(order_id, f"no order with id {order_id}")  # private data the model has never seen

FUNCTIONS = {"multiply": multiply, "days_between": days_between, "order_status": order_status}


# --- 2. What the model sees: only names, descriptions and argument types. Never the code. ---
def tool(name, description, **params):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "required": list(params),
                       "properties": {p: {"type": t, "description": d} for p, (t, d) in params.items()}}}}

TOOLS = [
    tool("multiply", "Multiply two numbers exactly.", a=("number", "first number"), b=("number", "second number")),
    tool("days_between", "Count the days between two dates.",
         start=("string", "start date, YYYY-MM-DD"), end=("string", "end date, YYYY-MM-DD")),
    tool("order_status", "Look up the status of a customer order in the shop database.",
         order_id=("string", "order id, like A-1000")),
]

QUESTIONS = [  # (question, the true answer as a string we can search for)
    ("What is 4817 times 2963?", "14272771"),
    ("How many days are there from 2026-03-14 to 2026-11-02?", "233"),
    ("What is the status of order A-1042?", "shipped"),
    ("What is the capital of France?", "Paris"),  # no tool needed: does the model know that?
]


def chat(messages, tools=None):
    body = {"model": MODEL, "messages": messages, "stream": False, "options": {"temperature": 0}}
    if tools:
        body["tools"] = tools  # this one field is what turns tool calling on
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req))["message"]


def run_tool(call):
    name, args = call["function"]["name"], call["function"]["arguments"]
    if name not in FUNCTIONS:  # the model can invent tools that don't exist; never trust the name blindly
        return f"error: unknown tool {name}"
    try:
        return str(FUNCTIONS[name](**args))
    except Exception as e:  # bad arguments come back as text, so the model can see what went wrong
        return f"error: {e}"


def answer_with_tools(question):
    messages = [{"role": "user", "content": question}]
    reply = chat(messages, TOOLS)
    calls = reply.get("tool_calls") or []
    if not calls:
        return reply["content"], []  # the model chose to answer directly
    messages.append(reply)  # keep the model's request in the history, so it knows what it asked for
    log = []
    for call in calls:
        result = run_tool(call)
        log.append((call["function"]["name"], call["function"]["arguments"], result))
        messages.append({"role": "tool", "tool_name": call["function"]["name"], "content": result})
    # ponytail: one round of tool calls only; project 12 turns this into a loop
    # Send TOOLS again: without them this model's prompt template hides the tool result, and it says "I have no access".
    return chat(messages, TOOLS)["content"], log


def short(text, n=90):
    text = " ".join(text.split())
    return text if len(text) <= n else text[: n - 3] + "..."


def main():
    # Self-check part 1: the functions and the dispatcher, without any model.
    assert run_tool({"function": {"name": "multiply", "arguments": {"a": 4817, "b": 2963}}}) == "14272771"
    assert run_tool({"function": {"name": "days_between", "arguments": {"start": "2026-03-14", "end": "2026-11-02"}}}) == "233"
    assert run_tool({"function": {"name": "rm_rf", "arguments": {}}}).startswith("error")
    assert run_tool({"function": {"name": "multiply", "arguments": {"x": 1}}}).startswith("error")

    score = {"alone": 0, "tools": 0}
    t0 = time.time()
    for i, (q, truth) in enumerate(QUESTIONS, 1):
        alone = chat([{"role": "user", "content": q}])["content"]
        final, log = answer_with_tools(q)
        ok_alone = truth in alone.replace(",", "")  # "14,272,771" counts as right too
        ok_tools = truth in final.replace(",", "")
        score["alone"] += ok_alone
        score["tools"] += ok_tools
        print(f"\n[{i}] {q}   (true answer: {truth})")
        print(f"  no tools   {'right' if ok_alone else 'WRONG'}  {short(alone)}")
        for name, args, result in log:
            print(f"  -> model asks: {name}({json.dumps(args)})")
            print(f"  <- Python returns: {result}")
        if not log:
            print("  -> model asks for no tool")
        print(f"  with tools {'right' if ok_tools else 'WRONG'}  {short(final)}")

    n = len(QUESTIONS)
    print(f"\nScore without tools: {score['alone']}/{n}   with tools: {score['tools']}/{n}   ({time.time() - t0:.0f}s)")
    # Self-check part 2: tools must help on the questions that need them.
    assert score["tools"] >= 3 and score["tools"] > score["alone"], "tool calling did not help"
    print("Self-check passed.")


if __name__ == "__main__":
    main()
