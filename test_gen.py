"""Self-checks for the generators. Run: python test_gen.py blood|public|other [kit_dir]"""
import collections
import itertools
import json
import random
import re
import sys
import time

from gen_core import Retry, unique_clues
from gen_public import PUBLIC, Family


def draw(g, seed, d, tries=4000):
    r = random.Random(seed)
    for t in range(tries):
        try:
            return g(r, d), t
        except Retry:
            pass
    raise RuntimeError(f"{g.__name__} d={d}: no puzzle in {tries} tries")


def check_blood(kit):
    """The relation engine must reproduce every official gold answer of the statement-style blood puzzles."""
    bad = collections.Counter()
    for line in open(f"{kit}/data/train.jsonl", encoding="utf-8"):
        p = json.loads(line)
        if p["family"] != "blood" or '"' in p["question"].split("Assume")[0]:
            continue
        body, facts = p["question"].split("Assume")[0], []
        for a, rel, b in re.findall(r"([A-Z]\w+) is the (\w+) of ([A-Z]\w+)\.", body):
            facts.append((a, rel, b))
        for a, b, rel in re.findall(r"([A-Z]\w+) is ([A-Z]\w+)'s (\w+)\.", body):
            facts.append((a, rel, b))
        facts += [(a, x, None) for a, x in re.findall(r"([A-Z]\w+) is (male|female)\.", body)]
        a, b = re.search(r'sentence "(\w+) is (\w+)\'s _', p["question"]).groups()
        try:
            got = Family(facts).relations(a, b)
        except Retry:
            got = "RETRY"
        ok = got == {p["answer"]}
        bad["ok" if ok else "bad"] += 1
        if not ok and bad["bad"] <= 5:
            print(p["answer"], got, body)
    print("blood engine vs gold:", dict(bad))
    assert bad["bad"] == 0 and bad["ok"] > 3000


def check_csp():
    """The constraint solver must agree with plain brute force over all permutations."""
    for seed in range(60):
        r = random.Random(seed)
        n, items = 6, list(range(6))
        truth = dict(enumerate(r.sample(items, n)))
        pool = [((a, b), (lambda x, y, k=truth[a] - truth[b]: x - y == k), (a, b)) for a, b in itertools.permutations(items, 2)
                if abs(truth[a] - truth[b]) <= 2]
        pool += [((a, b), lambda x, y: x < y, (a, b)) for a, b in itertools.permutations(items, 2) if truth[a] < truth[b]]
        r.shuffle(pool)
        cl = unique_clues({i: tuple(items) for i in items}, [items], truth, pool)
        brute = [p for p in itertools.permutations(items) if all(f(*(p[v] for v in sc)) for sc, f, _ in cl)]
        assert brute == [tuple(truth[i] for i in items)], (seed, len(brute))
    print("constraint solver = brute force on 60 puzzles")


def check_family(gens, levels, n, show):
    from evaluate import normalize_answer  # official scorer
    for name, g in gens.items():
        t0, tries, ans = time.time(), 0, collections.Counter()
        for d in levels:
            for i in range(n):
                render, t = draw(g, hash((d, i)) % 10**9, d)
                tries += t
                for skin in (0, 1):
                    q, a, at = render(random.Random(i * 2 + skin))
                    assert normalize_answer(a, at) != "" and len(a) <= 64 and "\n" not in a, (name, a, at)
                    assert "{" not in q and "None" not in q and "  " not in q, q
                ans[a] += 1
        k = n * len(levels)
        print(f"{name:12s} ok  {(time.time() - t0) / k * 1000:6.1f} ms/puzzle  {tries / k:5.1f} redraws  top answer "
              f"{ans.most_common(1)[0][1] / k:.0%} {ans.most_common(1)[0][0]}", flush=True)
        if show:
            for d in (levels[0], levels[-1]):
                q, a, at = draw(g, 7, d)[0](random.Random(3))
                print(f"--- d{d}\n{q}\n=> {a} ({at})")


if __name__ == "__main__":
    kit = "../small_brain_big_reasoning_starter_kit"
    sys.path.insert(0, kit)
    what = sys.argv[1]
    if what == "blood":
        check_blood(kit)
        check_csp()
    elif what == "public":
        only = sys.argv[2].split(",") if len(sys.argv) > 2 else list(PUBLIC)
        check_family({k: PUBLIC[k] for k in only}, [4, 5, 6, 7, 8], 12, "-v" in sys.argv)
    else:
        from gen_other import OTHER
        only = sys.argv[2].split(",") if len(sys.argv) > 2 and sys.argv[2] != "-v" else list(OTHER)
        check_family({k: OTHER[k] for k in only}, [1, 3, 5], 15, "-v" in sys.argv)
