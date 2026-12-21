#!/usr/bin/env python3
import sys, json, re, urllib.request, subprocess, tempfile

URL = "http://127.0.0.1:8888/v1/chat/completions"
MODEL = "Qwen4-35B-A3B-XENO"

def ask(prompt, max_tokens=512, temp=0.0):
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temp,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    r = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=180) as resp:
        obj = json.loads(resp.read().decode())
    return obj["choices"][0]["message"]["content"]

TESTS = []

def run_tests(save_path=None, compare_path=None):
    results = {}
    passed = 0
    total = 0

    # 1. Math reasoning
    total += 1
    out = ask("A store sells apples for $1.25 each and oranges for $0.80 each. Maya buys 7 apples and 12 oranges, then uses a $3.50 coupon. How much does she pay? End your answer with the exact dollar amount like $14.85.", max_tokens=256)
    # 7*1.25 = 8.75, 12*0.80 = 9.60, sum = 18.35, -3.50 = 14.85
    ok = "14.85" in out
    passed += int(ok)
    results["math_1"] = {"ok": ok, "text": out}
    print(f"[{'PASS' if ok else 'FAIL'}] math_1: {out[:100].replace(chr(10),' ')}")

    # 2. Multi-step math
    total += 1
    out = ask("Compute (37 * 43) - (19 * 29) + 144. Show steps and give the final integer.", max_tokens=256)
    # 1591 - 551 + 144 = 1184
    ok = "1184" in out
    passed += int(ok)
    results["math_2"] = {"ok": ok, "text": out}
    print(f"[{'PASS' if ok else 'FAIL'}] math_2: {out[:100].replace(chr(10),' ')}")

    # 3. Logic puzzle
    total += 1
    out = ask("Alice is taller than Bob. Charlie is shorter than Bob. Diana is taller than Alice. Who is the second tallest? Answer clearly.", max_tokens=128)
    ok = "Alice" in out
    passed += int(ok)
    results["logic_1"] = {"ok": ok, "text": out}
    print(f"[{'PASS' if ok else 'FAIL'}] logic_1: {out[:100].replace(chr(10),' ')}")

    # 4. Strict JSON extraction
    total += 1
    out = ask('Extract the person, city, and year from this sentence as valid JSON only (no markdown): "Dr. Elena Rostova moved to Zurich in 2019 to lead the robotics lab." Keys: person, city, year (integer).', max_tokens=128)
    try:
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", out.strip())
        obj = json.loads(cleaned)
        ok = ("Elena Rostova" in str(obj.get("person", "")) and obj.get("city") == "Zurich" and obj.get("year") == 2019)
    except Exception:
        ok = False
    passed += int(ok)
    results["json_1"] = {"ok": ok, "text": out}
    print(f"[{'PASS' if ok else 'FAIL'}] json_1: {out[:100].replace(chr(10),' ')}")

    # 5. Executable Python code generation (Dijkstra shortest path)
    total += 1
    out = ask("Write a Python function `shortest_path(graph, start, end)` using Dijkstra's algorithm where `graph` is a dict mapping node -> list of (neighbor, weight). Return the minimum distance as an int/float, or None if unreachable. Output only a single ```python code block.", max_tokens=512)
    m = re.search(r"```python\s*(.*?)```", out, re.S)
    code = m.group(1) if m else out
    test_harness = code + """
g = {
    'A': [('B', 4), ('C', 1)],
    'B': [('D', 1)],
    'C': [('B', 2), ('D', 5)],
    'D': [],
    'E': []
}
assert shortest_path(g, 'A', 'D') == 4, f"got {shortest_path(g, 'A', 'D')}"
assert shortest_path(g, 'A', 'A') == 0
assert shortest_path(g, 'A', 'E') is None
print("EXEC_OK")
"""
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=True) as f:
            f.write(test_harness)
            f.flush()
            p = subprocess.run([sys.executable, f.name], capture_output=True, text=True, timeout=10)
            ok = p.returncode == 0 and "EXEC_OK" in p.stdout
    except Exception:
        ok = False
    passed += int(ok)
    results["code_dijkstra"] = {"ok": ok, "text": out}
    print(f"[{'PASS' if ok else 'FAIL'}] code_dijkstra")

    # 6. Executable Python code generation (LRU cache)
    total += 1
    out = ask("Write a concise Python class `LRUCache(capacity: int)` using `collections.OrderedDict` with `get(key) -> int` (returns -1 if missing) and `put(key, value)` in O(1) time. Output only a single ```python code block.", max_tokens=512)
    m = re.search(r"```python\s*(.*?)```", out, re.S)
    code = m.group(1) if m else out
    test_harness = code + """
c = LRUCache(2)
c.put(1, 10)
c.put(2, 20)
assert c.get(1) == 10
c.put(3, 30)
assert c.get(2) == -1
c.put(4, 40)
assert c.get(1) == -1
assert c.get(3) == 30
assert c.get(4) == 40
print("EXEC_OK")
"""
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=True) as f:
            f.write(test_harness)
            f.flush()
            p = subprocess.run([sys.executable, f.name], capture_output=True, text=True, timeout=10)
            ok = p.returncode == 0 and "EXEC_OK" in p.stdout
    except Exception:
        ok = False
    passed += int(ok)
    results["code_lru"] = {"ok": ok, "text": out}
    print(f"[{'PASS' if ok else 'FAIL'}] code_lru")

    # 7. Factual QA
    total += 1
    out = ask("What is the time complexity of building a binary heap from an unsorted array of n elements using Floyd's bottom-up algorithm? State the tight Big-O bound and briefly explain why.", max_tokens=200)
    ok = ("O(n)" in out or "O(N)" in out)
    passed += int(ok)
    results["cs_qa"] = {"ok": ok, "text": out}
    print(f"[{'PASS' if ok else 'FAIL'}] cs_qa: {out[:100].replace(chr(10),' ')}")

    print(f"\nQUALITY SCORE: {passed}/{total}")

    if save_path:
        with open(save_path, "w") as f:
            json.dump(results, f, indent=2)
    if compare_path:
        with open(compare_path) as f:
            ref = json.load(f)
        exact = 0
        sims = []
        for k, v in results.items():
            t1, t2 = v["text"].strip(), ref[k]["text"].strip()
            if t1 == t2:
                exact += 1
            # token-level Jaccard / prefix match
            w1, w2 = t1.split(), t2.split()
            common = sum(1 for a, b in zip(w1, w2) if a == b)
            sims.append(common / max(1, max(len(w1), len(w2))))
        print(f"VS REFERENCE: exact_match={exact}/{total}, mean_prefix_word_match={100*sum(sims)/len(sims):.1f}%")

    if passed < total:
        sys.exit(1)

if __name__ == "__main__":
    save_p = sys.argv[2] if len(sys.argv) >= 3 and sys.argv[1] == "--save" else None
    cmp_p = sys.argv[2] if len(sys.argv) >= 3 and sys.argv[1] == "--compare" else None
    run_tests(save_p, cmp_p)
