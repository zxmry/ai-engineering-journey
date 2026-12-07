# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Structured output: turn messy customer messages into JSON that code can trust.

1. plain:       ask for JSON in the prompt, then json.loads() the reply. One try.
2. retry:       validate the reply; if broken, send the errors back and ask for a fix. Up to 3 tries.
3. constrained: give Ollama the JSON schema. It only lets the model pick tokens that fit it.
"""
import json, re, sys, urllib.request

MODEL = "llama3.2:3b"
URL = "http://localhost:11434/api/chat"

# The contract our code needs. Same shape as JSON Schema, so we can hand it to Ollama in mode 3.
SCHEMA = {
    "type": "object", "properties": {
        "customer": {"type": "string"}, "item": {"type": "string"},
        "quantity": {"type": "integer"}, "unit_price": {"type": "number"},
        "delivery_date": {"type": "string"}, "urgent": {"type": "boolean"},
    },
    "required": ["customer", "item", "quantity", "unit_price", "delivery_date", "urgent"],
}

# Messy inputs, with the true answer for two fields so we can check "valid" vs "correct".
MESSAGES = [
    ("Hi, this is Maria Lopez. I'd like three blue desk lamps at $24.50 each, delivered by January 14th 2027. No rush.", 3, "2027-01-14"),
    ("URGENT!!! need 12 boxes of A4 paper ($8 a box) by 2026-12-10 - Tom Becker, office manager", 12, "2026-12-10"),
    ("hey it's jun. can u send a dozen coffee mugs, 6.99 per mug, before christmas eve 2026? thx", 12, "2026-12-24"),
    ("Order for Priya N.: 1 standing desk, 389.00 USD. Deliver 3 Feb 2027. Please treat as high priority.", 1, "2027-02-03"),
    ("This is Sam. Two ergonomic chairs please, one-fifty each. Delivery the 1st of March 2027, whenever is fine.", 2, "2027-03-01"),
    ("From: Olu Adebayo. Need 40 whiteboard markers at 1.25 each, delivery 2026-12-18. It's urgent, class starts soon.", 40, "2026-12-18"),
]

PROMPT = ("Extract the order from the message below as JSON with these keys: customer (string), "
          "item (string), quantity (integer), unit_price (number, no currency sign), "
          "delivery_date (string, YYYY-MM-DD), urgent (true or false).\n\nMessage: {msg}")


def chat(messages, fmt=None):
    """One call to Ollama. temperature=0 so every run gives the same table."""
    body = {"model": MODEL, "messages": messages, "stream": False,
            "options": {"temperature": 0, "seed": 42, "num_predict": 300}}
    if fmt:
        body["format"] = fmt   # constrained decoding: the server masks tokens that would break the schema
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=120).read())["message"]["content"]


def validate(text):
    """Parse and check one reply. Returns (data, errors). Empty errors means our code can use it.
    This is what pydantic or a JSON Schema library does for you; here it is spelled out."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        return None, [f"not valid JSON ({e.msg} at char {e.pos}); reply with only the JSON object"]
    if not isinstance(data, dict):
        return None, ["the top level must be a JSON object"]
    errors = []
    types = {"string": str, "integer": int, "number": (int, float), "boolean": bool}
    for key in SCHEMA["required"]:
        want = SCHEMA["properties"][key]["type"]
        if key not in data:
            errors.append(f"missing key '{key}'")
        # bool is a subclass of int in Python, so True would sneak through as an integer without this check
        elif not isinstance(data[key], types[want]) or (want != "boolean" and isinstance(data[key], bool)):
            errors.append(f"'{key}' must be a {want}, got {data[key]!r}")
    # Rules the type alone cannot express: a sane quantity and a real date format.
    if isinstance(data.get("quantity"), int) and data["quantity"] < 1:
        errors.append("'quantity' must be at least 1")
    if isinstance(data.get("delivery_date"), str) and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", data["delivery_date"]):
        errors.append(f"'delivery_date' must look like YYYY-MM-DD, got {data['delivery_date']!r}")
    return data, errors


def plain(msg):
    return chat([{"role": "user", "content": PROMPT.format(msg=msg)}]), 1


def retry(msg, max_tries=3):
    # Keep the whole conversation, so the model sees its own broken answer next to the error list.
    convo = [{"role": "user", "content": PROMPT.format(msg=msg)}]
    for attempt in range(1, max_tries + 1):
        reply = chat(convo)
        _, errors = validate(reply)
        if not errors:
            return reply, attempt
        convo += [{"role": "assistant", "content": reply},
                  {"role": "user", "content": "That is not usable. Fix these problems and reply with only "
                                              "the corrected JSON object:\n- " + "\n- ".join(errors)}]
    return reply, max_tries


def constrained(msg):
    return chat([{"role": "user", "content": PROMPT.format(msg=msg)}], fmt=SCHEMA), 1


MODES = {"plain": plain, "retry": retry, "constrained": constrained}


def main():
    # Self-check: the validator is the referee, so it must be right before we trust any score.
    good = '{"customer":"A","item":"b","quantity":2,"unit_price":1.5,"delivery_date":"2027-01-01","urgent":false}'
    assert validate(good)[1] == []
    assert validate("```json\n" + good + "\n```")[1]                    # code fences break json.loads
    assert validate(good.replace("2,", '"2",'))[1]                      # "2" is a string, not an integer
    assert validate(good.replace("2027-01-01", "Jan 1"))[1]             # wrong date format

    rows, first_bad = [], None
    for i, (msg, true_qty, true_date) in enumerate(MESSAGES, 1):
        row = []
        for name, fn in MODES.items():
            reply, tries = fn(msg)
            data, errors = validate(reply)
            correct = not errors and data["quantity"] == true_qty and data["delivery_date"] == true_date
            row.append((not errors, correct, tries))
            if name == "plain" and errors and first_bad is None:
                first_bad = (msg, reply, errors)
        rows.append(row)
        print(f"  message {i}/{len(MESSAGES)} done", file=sys.stderr)

    print("\nvalid = our code can use it, correct = quantity and date match the truth\n")
    print(f"{'#':>2}  " + "  ".join(f"{n:>22}" for n in MODES))
    for i, row in enumerate(rows, 1):
        cells = [f"{'valid' if v else 'BROKEN'}{', correct' if c else ', wrong' if v else ''}"
                 + (f" ({t} tries)" if t > 1 else "") for v, c, t in row]
        print(f"{i:>2}  " + "  ".join(f"{c:>22}" for c in cells))

    n = len(MESSAGES)
    print(f"\n{'mode':<13}{'valid':>7}{'correct':>9}{'model calls':>13}")
    totals = {}
    for j, name in enumerate(MODES):
        valid = sum(r[j][0] for r in rows)
        totals[name] = valid
        print(f"{name:<13}{valid:>5}/{n}{sum(r[j][1] for r in rows):>7}/{n}{sum(r[j][2] for r in rows):>13}")

    if first_bad:
        msg, reply, errors = first_bad
        print(f"\nA reply the plain mode could not use:\n  {msg}\n--- model said ---\n{reply.strip()}")
        print("--- validator said ---\n  " + "\n  ".join(errors))

    # The point: validation plus feedback, or constraints, must never do worse than hoping.
    assert totals["retry"] >= totals["plain"] and totals["constrained"] >= totals["plain"]
    print("\nSelf-check passed.")


if __name__ == "__main__":
    main()
