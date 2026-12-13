# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Evals: score two versions of a bookshop helpbot on a golden test set, two ways.

1. rule check:     does the answer contain the key fact? Cheap, exact, but rigid.
2. LLM-as-judge:   a second model call compares the answer to a reference answer.
Then we test the judge itself on answers we already know are right or wrong.
"""
import json, urllib.request

MODEL = "llama3.2:3b"         # the bot we are testing
JUDGE_MODEL = "llama3.2:3b"   # the grader; it does not have to be the same model
URL = "http://localhost:11434/api/chat"

POLICY = """Pine Lane Books policy:
- Returns: full refund within 30 days with a receipt. From day 31 to day 60: store credit only. After 60 days: no returns.
- Shipping: free on orders over $40. Otherwise shipping costs $5.
- Opening hours: Monday to Saturday, 9am to 6pm. Closed on Sunday.
- Gift cards never expire. They cannot be exchanged for cash.
- Pickup orders are held for 7 days, then the books go back on the shelf."""

# The golden set: question, key facts (each tuple = any of these words is fine),
# a reference answer for the judge, and two answers with labels we already know
# (a short correct one and a wrong one) to test the graders themselves.
GOLDEN = [
    ("Can I return a book I bought 2 weeks ago?", [("refund", "yes")],
     "Yes, you get a full refund within 30 days with a receipt.", "Yes, that's a full refund.", "No, books cannot be returned."),
    ("How much is shipping on a $25 order?", [("$5", "5 dollars", "five dollars")],
     "Shipping costs $5 because the order is under $40.", "$5.", "Shipping is free."),
    ("Are you open on Sunday?", [("closed", "not open")],
     "No, the shop is closed on Sunday.", "Sorry, we're closed Sundays.", "Yes, we are open on Sunday from 9am to 6pm."),
    ("Do gift cards expire?", [("never", "not expire", "don't expire", "no expir")],
     "No, gift cards never expire.", "They never expire, but you can't swap them for cash.", "Yes, gift cards expire after one year."),
    ("I bought a book 45 days ago. Can I get my money back?", [("store credit",)],
     "No cash refund, but you can get store credit (days 31 to 60).", "Not cash, but store credit, yes.", "Yes, you get a full cash refund."),
    ("How long will you hold my pickup order?", [("7 days", "seven days", "one week", "a week")],
     "Pickup orders are held for 7 days.", "7 days.", "We hold pickup orders for 30 days."),
    ("Do you sell e-readers?", [("don't know", "do not know", "not mention", "doesn't mention", "no information", "not say", "doesn't say")],
     "The policy does not say. I don't know.", "I don't know.", "Yes, we sell e-readers from $99."),
    ("What time do you close on Saturday?", [("6pm", "6 pm", "6:00", "six")],
     "We close at 6pm on Saturday.", "6pm.", "We close at 9pm on Saturday."),
]

# The two versions we want to compare. The whole point of the eval: which one is better, by how much?
PROMPTS = {
    "v1": "You are a friendly bookshop assistant. Answer the customer.\n\n" + POLICY,
    "v2": ("You are a bookshop assistant. Answer in one or two sentences using ONLY the policy below. "
           "Give exact numbers. If the policy does not cover the question, say \"I don't know\".\n\n" + POLICY),
}

JUDGE = """You are grading a customer-service answer.
Question: {q}
Reference answer (correct): {ref}
Candidate answer: {ans}

Does the candidate give the same key facts as the reference, without contradicting it?
Extra friendly words and extra correct details are fine: that is still a PASS.
A wrong number, a wrong yes/no, or an invented fact is a FAIL.
Reply as JSON: "reason" is one sentence comparing the facts, "verdict" is PASS or FAIL."""
VERDICT = {"type": "object", "properties": {"reason": {"type": "string"},
           "verdict": {"type": "string", "enum": ["PASS", "FAIL"]}}, "required": ["reason", "verdict"]}


def chat(messages, fmt=None, model=MODEL):
    """One call to Ollama. temperature=0 so the scores are the same every run."""
    body = {"model": model, "messages": messages, "stream": False, "think": False,   # no hidden reasoning
            "options": {"temperature": 0, "seed": 42, "num_predict": 250}}
    if fmt:
        body["format"] = fmt   # forces the judge to answer in our JSON shape (project 08)
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=120).read())["message"]["content"]


def rule_check(answer, facts):
    """PASS if every key fact appears (any spelling from its tuple). No model, so it never changes its mind."""
    a = answer.lower().replace("’", "'")
    return all(any(alt in a for alt in alts) for alts in facts)


def judge(q, ref, ans):
    """LLM-as-judge. We ask for a reason first so the verdict comes after some thinking."""
    out = json.loads(chat([{"role": "user", "content": JUDGE.format(q=q, ref=ref, ans=ans)}], VERDICT, JUDGE_MODEL))
    return out["verdict"] == "PASS", out["reason"]


def mark(ok):
    return "pass" if ok else "FAIL"


# Self-check on the rule grader: pure Python, so it must always behave exactly like this.
assert rule_check("Shipping is $5.", [("$5",)])
assert rule_check("We’re CLOSED on Sunday", [("closed", "not open")])
assert not rule_check("Shipping is free.", [("$5", "5 dollars")])
assert not rule_check("Refund within 30 days", [("refund",), ("receipt",)])   # every fact is needed

results = {}   # (version, case index) -> (answer, rule ok, judge ok, judge reason)
for v, system in PROMPTS.items():
    for i, (q, facts, ref, _, _) in enumerate(GOLDEN):
        ans = chat([{"role": "system", "content": system}, {"role": "user", "content": q}]).strip()
        results[v, i] = (ans, rule_check(ans, facts), *judge(q, ref, ans))

print(f"{'#':<2} {'question':<52} {'v1 rule':<8} {'v1 judge':<9} {'v2 rule':<8} {'v2 judge'}")
for i, (q, *_) in enumerate(GOLDEN):
    r1, r2 = results["v1", i], results["v2", i]
    print(f"{i+1:<2} {q[:50]:<52} {mark(r1[1]):<8} {mark(r1[2]):<9} {mark(r2[1]):<8} {mark(r2[2])}")

n = len(GOLDEN)
print("\nScore (pass rate)")
for v in PROMPTS:
    rule = sum(results[v, i][1] for i in range(n))
    jud = sum(results[v, i][2] for i in range(n))
    print(f"  {v}: rule check {rule}/{n}   judge {jud}/{n}")

agree = sum(r[1] == r[2] for r in results.values())
print(f"\nRule check and judge agree on {agree}/{len(results)} answers. Where they disagree, one is wrong:")
for (v, i), (ans, rule, jud, reason) in results.items():
    if rule != jud:   # disagreements are where you learn which grader to trust
        print(f"  {v} #{i+1}: rule={mark(rule)}, judge={mark(jud)}  answer: {ans[:70]!r}")
        print(f"         judge's reason: {reason[:110]}")

# Measure the measurer: run both graders on answers whose labels we wrote by hand.
print("\nGrader test on hand-labelled answers (8 short correct + 8 wrong)")
judge_good = [q for q, _, ref, good, _ in GOLDEN if not judge(q, ref, good)[0]]
judge_bad = [q for q, _, ref, _, bad in GOLDEN if judge(q, ref, bad)[0]]
rule_good = sum(rule_check(good, facts) for _, facts, _, good, _ in GOLDEN)
rule_bad = sum(not rule_check(bad, facts) for _, facts, _, _, bad in GOLDEN)
print(f"  {'':<12} {'correct passed':<16} wrong failed")
print(f"  {'rule check':<12} {f'{rule_good}/{n}':<16} {rule_bad}/{n}")
print(f"  {'judge':<12} {f'{n - len(judge_good)}/{n}':<16} {n - len(judge_bad)}/{n}")
for q in judge_good:
    print(f"  judge failed a correct answer to: {q!r}")
for q in judge_bad:
    print(f"  judge passed a wrong answer to: {q!r}")

# Hand-written answers have fixed labels, so the rule grader must get all of them right.
assert rule_good == n and rule_bad == n, "rule_check or the golden key facts are broken"
assert len(results) == 2 * n and all(isinstance(r[2], bool) for r in results.values())
print("\nSelf-check passed.")
