"""Ask the model, compile its C++, judge against Python reference solutions. Commits results after each step."""
import json, random, re, subprocess, sys, time, heapq
import requests
sys.path.insert(0, ".")
from kaden_code_directive import SYSTEM_DIRECTIVE

START = time.time()
BUDGET = 270 * 60
OUT = "actions_test/RESULTS.md"
rnd = random.Random(2027)

def push(text):
    open(OUT, "a").write(text + "\n")
    print(text, flush=True)
    subprocess.run(f'git add {OUT} && git commit -qm "test results [skip ci]" && git pull -q --rebase && git push -q', shell=True)

def ask(user, max_tokens, system=SYSTEM_DIRECTIVE):
    t0 = time.time(); first = None; text = ""; timing = {}; last = 0
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
    body = {"messages": msgs, "max_tokens": max_tokens, "temperature": 0.2, "top_p": 0.95, "stream": True,
            "chat_template_kwargs": {"enable_thinking": False}, "timings_per_token": True}
    with requests.post("http://127.0.0.1:8080/v1/chat/completions", json=body, stream=True, timeout=(30, 7200)) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line.startswith(b"data: ") or line == b"data: [DONE]": continue
            j = json.loads(line[6:])
            timing = j.get("timings", timing)
            if not j.get("choices"): continue
            d = j["choices"][0]["delta"]
            piece = d.get("content") or ""
            if piece or d.get("reasoning_content"):
                first = first or time.time() - t0
                n = timing.get("predicted_n", 0)
                if n >= last + 50:
                    last = n
                    print(f"  ... {n} tok, {timing.get('predicted_per_second', 0):.3f} tok/s", flush=True)
            text += piece
            if time.time() - START > BUDGET: break
    info = f"{timing.get('predicted_n','?')} tokens, {timing.get('predicted_per_second',0):.3f} tok/s, first token {first or 0:.0f}s, total {time.time()-t0:.0f}s"
    return text, info

def judge(code, cases, tl):
    open("sol.cpp", "w").write(code)
    c = subprocess.run("g++ -std=c++20 -O2 sol.cpp -o sol", shell=True, capture_output=True, text=True)
    if c.returncode: return "COMPILE ERROR: " + c.stderr[:600]
    for i, (inp, exp) in enumerate(cases, 1):
        try: p = subprocess.run("./sol", input=inp, capture_output=True, text=True, timeout=tl)
        except subprocess.TimeoutExpired: return f"TIME LIMIT on test {i}/{len(cases)}"
        if p.returncode: return f"RUNTIME ERROR on test {i}/{len(cases)}"
        if p.stdout.split() != exp.split(): return f"WRONG ANSWER on test {i}/{len(cases)}"
    return f"ACCEPTED {len(cases)}/{len(cases)}"

j = lambda *a: " ".join(map(str, a))

def c1():
    return [(f"{w}\n", "YES" if w > 2 and w % 2 == 0 else "NO") for w in range(1, 101)]

def c2():
    def ref(a):
        best = cur = a[0]
        for x in a[1:]: cur = max(x, cur + x); best = max(best, cur)
        return best
    out = []
    for n in [1, 2, 5, 8, 20, 100] * 4 + [200000]:
        a = [rnd.randint(-10**9, 10**9) for _ in range(n)]
        out.append((f"1\n{n}\n{j(*a)}\n", str(ref(a))))
    out.append(("1\n200000\n" + j(*[10**9] * 200000) + "\n", str(2 * 10**14)))
    return out

def c3():
    def ref(a, x):
        seen = {}; s = 0
        for v in a: s += seen.get(v ^ x, 0); seen[v] = seen.get(v, 0) + 1
        return s
    out = []
    for n in [2, 3, 10, 50] * 6 + [200000]:
        m = 7 if n < 100 else 10**9
        a = [rnd.randint(0, m) for _ in range(n)]; x = rnd.choice([0, a[0] ^ a[-1]])
        out.append((f"{n} {x}\n{j(*a)}\n", str(ref(a, x))))
    out.append(("200000 0\n" + j(*[5] * 200000) + "\n", str(200000 * 199999 // 2)))
    return out

def c4():
    def ref(a):
        st = []; dp = [0] * len(a); s = 0
        for i, v in enumerate(a):
            while st and a[st[-1]] >= v: st.pop()
            p = st[-1] if st else -1
            dp[i] = (dp[p] if p >= 0 else 0) + v * (i - p); st.append(i); s += dp[i]
        return s % (10**9 + 7)
    out = []
    for n in [1, 2, 6, 30] * 6 + [200000]:
        a = [rnd.randint(1, 10**9 if n > 30 else 5) for _ in range(n)]
        out.append((f"{n}\n{j(*a)}\n", str(ref(a))))
    a = list(range(1, 200001))
    out.append(("200000\n" + j(*a) + "\n", str(ref(a))))
    return out

def c5():
    def ref(n, E):
        g = [[] for _ in range(n)]
        for u, v, w in E: g[u].append((v, w))
        d = {(0, 0): 0}; q = [(0, 0, 0)]
        while q:
            c, u, k = heapq.heappop(q)
            if c > d[u, k]: continue
            if u == n - 1 and k == 1: return c
            for v, w in g[u]:
                for nk, nw in [(k, w)] + ([(1, w // 2)] if k == 0 else []):
                    if c + nw < d.get((v, nk), 1e30):
                        d[v, nk] = c + nw; heapq.heappush(q, (c + nw, v, nk))
    out = []
    for n in [2, 3, 5, 8] * 6 + [50000]:
        E = [(i, i + 1, rnd.randint(1, 10**9)) for i in range(n - 1)]
        E += [(rnd.randrange(n), rnd.randrange(n), rnd.randint(1, 10**9)) for _ in range(2 * n)]
        out.append((f"{n} {len(E)}\n" + "".join(f"{u+1} {v+1} {w}\n" for u, v, w in E), str(ref(n, E))))
    return out

PROBLEMS = [
 ("P1 parity (about CF 800)", "Given an integer w (1<=w<=100), print YES if w can be split into two positive even integers, otherwise NO.", c1),
 ("P2 max subarray (about CF 1100)", "Input: t test cases. Each: n (1<=n<=2e5), then n integers with |a_i|<=1e9. Sum of n <= 2e5. For each test print the maximum sum of a non-empty contiguous subarray.", c2),
 ("P3 xor pairs (about CF 1400)", "Input: n x, then n integers (2<=n<=2e5, 0<=a_i,x<=1e9). Print the number of pairs i<j with a_i XOR a_j = x.", c3),
 ("P4 subarray minimums (about CF 1600)", "Input: n (1<=n<=2e5), then n integers 1<=a_i<=1e9. Print the sum of min(a_l..a_r) over all subarrays, modulo 1000000007.", c4),
 ("P5 one half-price edge (about CF 1800)", "Input: n m, then m directed edges u v w (2<=n<=1e5, m<=3e5, 1<=w<=1e9). Vertex n is reachable from vertex 1. You must halve the weight of exactly one edge traversal on your path (floor(w/2)). Print the minimum path cost from 1 to n.", c5),
]

push(f"# Kaden Code 31B test on GitHub Actions ({time.strftime('%F %T')} UTC)\n")
t, info = ask("What is 17*23, and what is your name? Answer in one sentence.", 80, None)
push(f"## Sanity check (no directive)\n{info}\n\n> {t!r}\n")
for name, stmt, cases in PROBLEMS:
    if time.time() - START > BUDGET - 900:
        push(f"## {name}\nSKIPPED: time budget\n"); continue
    t, info = ask(stmt + "\nKeep any reasoning very short, then give one complete C++20 program in a ```cpp block.", 1500)
    blocks = re.findall(r"```(?:cpp|c\+\+)\s*\n(.*?)```", t, re.S)
    verdict = judge(blocks[-1], cases(), 4) if blocks else "NO COMPLETE CODE BLOCK"
    push(f"## {name}: **{verdict}**\n{info}\n\n<details><summary>model output</summary>\n\n````\n{t}\n````\n</details>\n")
push("Run finished.")
