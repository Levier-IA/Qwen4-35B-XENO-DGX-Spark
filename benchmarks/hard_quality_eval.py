#!/usr/bin/env python3
import sys, json, re, time, urllib.request, subprocess, tempfile

URL = "http://127.0.0.1:8888/v1/chat/completions"
MODEL = "Qwen4-35B-A3B-XENO"

def ask(prompt, max_tokens=600, temp=0.0):
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temp,
        "top_p": 0.95,
        "top_k": 20,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    r = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=180) as resp:
        return json.loads(resp.read().decode())["choices"][0]["message"]["content"]

def run_py(code, tests):
    m = re.search(r"```python\s*(.*?)```", code, re.S)
    src = (m.group(1) if m else code) + "\n" + tests + "\nprint('EXEC_OK')\n"
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=True) as f:
            f.write(src)
            f.flush()
            p = subprocess.run([sys.executable, f.name], capture_output=True, text=True, timeout=10)
            return p.returncode == 0 and "EXEC_OK" in p.stdout, (p.stderr or p.stdout)[-200:]
    except Exception as e:
        return False, str(e)

def distinct_n(text, n):
    toks = re.findall(r"\w+", text.lower())
    if len(toks) < n:
        return 1.0
    grams = [tuple(toks[i:i+n]) for i in range(len(toks)-n+1)]
    return len(set(grams)) / len(grams)

def main():
    label = sys.argv[1] if len(sys.argv) > 1 else "run"
    out_file = sys.argv[2] if len(sys.argv) > 2 else f"/tmp/eval_{label}.json"
    results = {}
    cats = {}

    def record(cat, name, ok, text, note=""):
        results[name] = {"cat": cat, "ok": ok, "text": text, "note": note}
        cats.setdefault(cat, [0, 0])
        cats[cat][0] += int(ok)
        cats[cat][1] += 1
        print(f"[{'PASS' if ok else 'FAIL'}] {cat}/{name} {note}")

    # --- HARD MATH (6) ---
    math_tasks = [
        ("math_mod", "What is the remainder when 7^100 is divided by 13? Give the exact integer.", "9"),
        ("math_comb", "How many distinct 5-letter strings can be formed by rearranging the letters of the word 'BANANA' if you must use 5 of the 6 letters? Give the exact integer.", "50"),
        # Wait: BANANA has B(1), A(3), N(2). Drop B -> AAANN: 5!/(3!2!)=10. Drop A -> BAANN: 5!/(2!2!)=30. Drop N -> BAAAN: 5!/(3!)=20. Total = 60!
        ("math_prob", "Two fair 6-sided dice are rolled. What is the probability that their sum is at least 9? Express as a simplified fraction a/b.", "5/18"),
        ("math_alg", "Solve for x: 3(2x - 5) + 4(x + 7) = 5(x - 2) + 48. Give the exact integer value of x.", "5"),
        # 6x-15+4x+28 = 5x-10+48 -> 10x+13 = 5x+38 -> 5x = 25 -> x = 5
        ("math_rate", "Pipe A fills a tank in 6 hours, Pipe B fills it in 10 hours, and Drain C empties it in 15 hours. If all three are opened together, how many hours does it take to fill the tank? Give the exact number.", "5"),
        # 1/6 + 1/10 - 1/15 = (5+3-2)/30 = 6/30 = 1/5 -> 5 hours
        ("math_seq", "Find the sum of all integers from 1 to 200 that are divisible by 3 or 5 (inclusive). Give the exact integer.", "9368"),
        # sum div 3: 3*(66*67/2)=6633; div 5: 5*(40*41/2)=4100; div 15: 15*(13*14/2)=1365; 6633+4100-1365 = 9368
    ]
    # fix math_comb answer to 60!
    math_tasks[1] = ("math_comb", "How many distinct 5-letter strings can be formed by choosing and arranging 5 of the 6 letters from 'BANANA'? Give the exact integer.", "60")
    for name, q, ans in math_tasks:
        txt = ask(q, max_tokens=450, temp=0.0)
        ok = bool(re.search(rf"(?<!\d){re.escape(ans)}(?!\d)", txt.split("\n")[-1]) or re.search(rf"\*\*{re.escape(ans)}\*\*|={re.escape(ans)}\b|= {re.escape(ans)}\b|answer is {re.escape(ans)}\b|{re.escape(ans)}\s*$", txt, re.I))
        record("math", name, ok, txt, f"(want {ans})")

    # --- HARD EXECUTABLE CODE (5) ---
    code_tasks = [
        ("code_expr", "Write a Python function `eval_expr(s: str) -> int` that evaluates an arithmetic expression with non-negative integers, `+`, `-`, `*`, `/` (integer truncation toward zero), parentheses `()`, and spaces, WITHOUT using `eval` or `exec`. Output only a ```python block.", """
assert eval_expr("3 + 2 * 2") == 7
assert eval_expr("(1 + (4 + 5 + 2) - 3) + (6 + 8)") == 23
assert eval_expr("14 - 3 / 2") == 13
assert eval_expr("(2 + 6 * 3 + 5 - (3 * 14 / 7 + 2) * 5) + 3") == -12
assert eval_expr("0") == 0
"""),
        ("code_trie", "Write a Python class `WildTrie` with `insert(word: str)` and `search(pattern: str) -> bool` where `.` matches any single character. Output only a ```python block.", """
t = WildTrie()
for w in ["bad", "dad", "mad", "pad", "apple"]:
    t.insert(w)
assert not t.search("pad.")
assert t.search("bad")
assert t.search(".ad")
assert t.search("b..")
assert not t.search("b.")
assert t.search("a..le")
assert not t.search("app")
"""),
        ("code_intervals", "Write a Python function `merge_and_intersect(a: list[tuple[int,int]], b: list[tuple[int,int]]) -> list[tuple[int,int]]` that first merges overlapping/adjacent intervals within `a` and within `b` separately, then returns the sorted list of non-empty intersections between the merged `a` and merged `b`. Output only a ```python block.", """
assert merge_and_intersect([(0,2),(5,10),(13,23),(24,25)], [(1,5),(8,12),(15,24),(25,26)]) == [(1,2),(5,5),(8,10),(15,23),(24,24),(25,25)]
assert merge_and_intersect([(1,3),(2,6)], [(4,8)]) == [(4,6)]
assert merge_and_intersect([], [(1,2)]) == []
"""),
        ("code_bellman", "Write a Python function `bellman_ford(n: int, edges: list[tuple[int,int,int]], src: int)` for vertices 0..n-1 with directed weighted edges `(u, v, w)`. Return a list of shortest distances from `src` (`float('inf')` if unreachable), or `None` if a negative-weight cycle is reachable from `src`. Output only a ```python block.", """
assert bellman_ford(4, [(0,1,4),(0,2,5),(1,2,-3),(2,3,4)], 0) == [0, 4, 1, 5]
assert bellman_ford(3, [(0,1,1),(1,2,-1),(2,1,-1)], 0) is None
assert bellman_ford(4, [(0,1,2),(2,3,-5),(3,2,1)], 0) == [0, 2, float('inf'), float('inf')]
"""),
        ("code_median", "Write a Python function `find_median_sorted(a: list[int], b: list[int]) -> float` that finds the median of two sorted arrays in O(log(min(m, n))) time. Output only a ```python block.", """
assert find_median_sorted([1, 3], [2]) == 2.0
assert find_median_sorted([1, 2], [3, 4]) == 2.5
assert find_median_sorted([], [1]) == 1.0
assert find_median_sorted([1, 2, 3, 4, 5], [6, 7, 8]) == 4.5
assert find_median_sorted([10], [1, 2, 3, 4, 5, 6, 7, 8, 9]) == 5.5
"""),
    ]
    for name, q, tests in code_tasks:
        txt = ask(q, max_tokens=700, temp=0.0)
        ok, err = run_py(txt, tests)
        record("code", name, ok, txt, "" if ok else f"ERR: {err.strip().splitlines()[-1] if err.strip() else ''}")

    # --- LOGIC & REASONING (3) ---
    txt = ask("On an island, knights always tell the truth and knaves always lie. You meet A and B. A says: 'At least one of us is a knave.' What are A and B? State clearly who is a knight and who is a knave.", max_tokens=300)
    ok = bool(re.search(r"A\b.*knight", txt, re.I) and re.search(r"B\b.*knave", txt, re.I))
    record("logic", "knights_knaves", ok, txt)

    txt = ask("Five tasks A, B, C, D, E must run sequentially (positions 1 to 5). Rules: A must run before B. C must run immediately after D. E cannot be first or last. B must be 5th. D cannot be 1st. Give the unique valid order from 1 to 5 (e.g., A, E, D, C, B).", max_tokens=350)
    # B=5, D!=1, E!=1,5, C=D+1 -> D can be 2 or 3. If D=2, C=3 -> 1,4 left for A,E -> E!=1 so A=1, E=4 -> A,D,C,E,B. If D=3, C=4 -> 1,2 left for A,E -> E!=1 so A=1, E=2 -> A,E,D,C,B! Wait: both valid! Check rules: A before B (1<5), C after D, E not 1/5, B=5, D!=1.
    ok = bool(re.search(r"A\s*,\s*E\s*,\s*D\s*,\s*C\s*,\s*B|A\s*,\s*D\s*,\s*C\s*,\s*E\s*,\s*B|A.*E.*D.*C.*B|A.*D.*C.*E.*B", txt))
    record("logic", "schedule_puzzle", ok, txt)

    txt = ask("If all bloops are razzies and some razzies are lazzies, does it necessarily follow that some bloops are lazzies? Answer Yes or No and briefly explain.", max_tokens=200)
    ok = bool(re.search(r"\bno\b", txt[:80], re.I))
    record("logic", "syllogism", ok, txt)

    # --- STRUCTURED / INSTRUCTION FOLLOWING (3) ---
    txt = ask('Return ONLY valid JSON (no markdown fences) with keys "items" (array of 3 objects each with "name": string, "price": number, "in_stock": boolean) and "total": number equal to the sum of prices. Items: Widget ($12.50, in stock), Gadget ($7.25, out of stock), Gizmo ($20.25, in stock).', max_tokens=300)
    try:
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", txt.strip())
        obj = json.loads(cleaned)
        ok = (len(obj["items"]) == 3 and abs(obj["total"] - 40.0) < 1e-6 and obj["items"][1]["in_stock"] is False)
    except Exception:
        ok = False
    record("struct", "nested_json", ok, txt)

    txt = ask("Write a 3-sentence paragraph about Mars. Every single sentence must start with the letter 'R'. Do not use bullet points.", max_tokens=200)
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", txt.strip()) if s.strip()]
    ok = (len(sents) == 3 and all(s.startswith("R") for s in sents))
    record("struct", "constraint_3R", ok, txt, f"(sents={len(sents)})")

    txt = ask("Write a SQL query (PostgreSQL) that returns each department's name and its second-highest distinct salary from tables `employees(id, name, dept_id, salary)` and `departments(id, name)`. Use a window function (`DENSE_RANK`). Output SQL only.", max_tokens=300)
    ok = ("DENSE_RANK" in txt.upper() and "PARTITION BY" in txt.upper() and "ORDER BY" in txt.upper() and "= 2" in txt)
    record("struct", "sql_dense_rank", ok, txt)

    # --- 8K MULTI-NEEDLE RECALL (3 needles in 1 prompt) ---
    filler = ("Distributed storage engines balance write amplification, compaction latency, and cache hit ratios across NVMe tiers. " * 110)
    prompt_8k = (
        filler + "\n[LOG-ALPHA: vault_pin=839204]\n" +
        filler + "\n[LOG-BETA: satellite_callsign=KESTREL-9]\n" +
        filler + "\n[LOG-GAMMA: calibration_offset=-0.0472]\n" +
        filler[:1500] + "\nList the exact values of vault_pin, satellite_callsign, and calibration_offset from the logs above."
    )
    txt = ask(prompt_8k, max_tokens=200)
    ok = ("839204" in txt and "KESTREL-9" in txt and "-0.0472" in txt)
    record("longctx", "multi_needle_8k", ok, txt)

    # --- NON-GREEDY PROSE QUALITY METRICS (temp=0.6, 3 prompts) ---
    prose_prompts = [
        ("prose_story", "Write a 220-word literary story about a retired watchmaker repairing a cracked pocket watch during a power outage."),
        ("prose_essay", "Write a 200-word essay on why silence is an active ingredient in music rather than merely the absence of sound."),
        ("prose_dialogue", "Write a 200-word tense dialogue between two engineers who discover a subtle bug 10 minutes before a rocket launch."),
    ]
    d2s, d3s = [], []
    for name, q in prose_prompts:
        txt = ask(q, max_tokens=320, temp=0.6)
        d2 = distinct_n(txt, 2)
        d3 = distinct_n(txt, 3)
        d2s.append(d2); d3s.append(d3)
        words = len(txt.split())
        ok = words >= 100 and d2 >= 0.70 and d3 >= 0.85
        record("prose_sampled", name, ok, txt, f"(words={words}, dist2={d2:.3f}, dist3={d3:.3f})")

    tot_p = sum(v[0] for v in cats.values())
    tot_n = sum(v[1] for v in cats.values())
    print("\n=== SUMMARY:", label, f"TOTAL={tot_p}/{tot_n} ===")
    for c, (p, n) in cats.items():
        print(f"  {c}: {p}/{n}")
    print(f"  prose_sampled mean dist2={sum(d2s)/len(d2s):.3f}, dist3={sum(d3s)/len(d3s):.3f}")

    with open(out_file, "w") as f:
        json.dump({"label": label, "total": [tot_p, tot_n], "cats": cats, "results": results}, f, indent=2)

if __name__ == "__main__":
    main()
