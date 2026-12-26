"""Puzzle types outside the 8 public families. TRAIN types widen practice; GATE and AUDIT types are never trained on."""
from __future__ import annotations

import itertools
import math
from fractions import Fraction as F

from gen_core import NUM, ORD, join, names, need, nth, numbered, unique_clues


# ==== types used for training ===============================================================================
def ranking(r, d):
    n = min(8, 4 + d // 2 + r.randint(0, 1))
    pos = r.sample(range(n), n)                           # 0 = most
    truth = dict(enumerate(pos))
    pool = [((a, b), lambda x, y: x < y, ("more", a, b)) for a, b in itertools.permutations(range(n), 2) if pos[a] < pos[b]]
    pool += [((a, b), lambda x, y: x + 1 == y, ("just", a, b)) for a, b in itertools.permutations(range(n), 2) if pos[a] + 1 == pos[b]]
    pool += [((a,), lambda x, k=pos[a]: x == k, ("rank", a, pos[a])) for a in range(n)]
    pool += [((a,), lambda x: x > 0, ("nottop", a)) for a in range(n) if pos[a]]
    w = {"more": .6, "just": 1.0, "rank": 1.4, "nottop": .8}
    pool.sort(key=lambda c: r.random() * w[c[2][0]])
    chosen = [c[2] for c in unique_clues({i: tuple(range(n)) for i in range(n)}, [list(range(n))], truth, pool)]
    k = r.randrange(n)
    ans = pos.index(k)
    need(("rank", ans, k) not in chosen)

    def render(s):
        p = names(s, n)
        more, most, least, noun = s.choice([("taller", "tallest", "shortest", "height"), ("older", "oldest", "youngest", "age"),
                                            ("heavier", "heaviest", "lightest", "weight"), ("faster", "fastest", "slowest", "speed"),
                                            ("richer", "richest", "poorest", "wealth")])

        def clue(c):
            a = p[c[1]]
            if c[0] == "more":
                return f"{a} is {more} than {p[c[2]]}."
            if c[0] == "just":
                return f"{a} is {more} than {p[c[2]]}, and nobody is between them in {noun}."
            if c[0] == "rank":
                return f"Exactly {NUM[c[2]] if c[2] else 'zero'} of the others {'is' if c[2] == 1 else 'are'} {more} than {a}."
            return f"{a} is not the {most}."
        q = f"Who is the {most}?" if k == 0 else f"Who is the {least}?" if k == n - 1 else f"Who is the {ORD[k + 1]} {most}?"
        return (f"{NUM[n].capitalize()} people, {join(s.sample(p, n))}, are compared by {noun}. No two are equal.\n"
                f"{numbered(s, map(clue, chosen))}\n{q}", p[ans], "name")
    return render


def class_rank(r, d):
    n = r.randint(20, 40 + 10 * d)
    a = r.randint(3, n - 3)
    if d <= 2:
        f = lambda s: (lambda p, w: f"{p} is {nth(a)} from the {w[0]} and {nth(n - a + 1)} from the {w[1]} in {w[2]}. How many {w[3]} are there?")(  # noqa: E731
            names(s, 1)[0], s.choice([("top", "bottom", "the class ranking", "students"), ("left end", "right end", "a row", "people"),
                                      ("front", "back", "a queue", "people")]))
        return lambda s: (f(s), str(n), "integer")
    b = r.randint(3, n - 3)
    need(abs(a - b) > 2)
    if r.random() < .5:                                   # swap places
        # a from left, other person b from left; after swapping A is at b
        fr = n - b + 1
        return lambda s: (lambda p, w: (f"In {w[2]}, {p[0]} is {nth(a)} from the {w[0]} and {p[1]} is {nth(fr)} from the {w[1]}. They swap "
                                        f"places, and {p[0]} is now {nth(b)} from the {w[0]}. How many people are there in {w[2].replace('a ', 'the ')}?",
                                        str(n), "integer"))(names(s, 2), s.choice([("left end", "right end", "a row"), ("front", "back", "a queue")]))
    gap = abs(a - b) - 1
    fr = n - b + 1
    third = r.randint(2, 6)
    need(max(a, b) + third <= n)
    ask = r.choice(["between", "third"])
    ans = gap if ask == "between" else n - (max(a, b) + third) + 1
    return lambda s: (lambda p: (f"In a row of {n} people, {p[0]} is {nth(a)} from the left end and {p[1]} is {nth(fr)} from the right end. "
                                 + (f"How many people are there between {p[0]} and {p[1]}?" if ask == "between" else
                                    f"{p[2]} stands {third} places to the right of whichever of the two is further right. What is {p[2]}'s "
                                    "position counted from the right end?"), str(ans), "integer"))(names(s, 3))


def _truth_statements(r, n, d):
    kinds = ["is", "same", "count", "or", "both"] if d >= 3 else ["is", "same", "is", "count"]
    out = []
    for i in range(n):
        k = r.choice(kinds)
        o = [j for j in range(n) if j != i]
        x, y = r.sample(o, 2)
        t, u, m = r.random() < .5, r.random() < .5, r.randint(1, n - 1)
        out.append({"is": (lambda v, x=x, t=t: v[x] == t, ("is", x, t)),
                    "same": (lambda v, x=x, y=y, t=t: (v[x] == v[y]) == t, ("same", x, y, t)),
                    "count": (lambda v, m=m: sum(v) == m, ("count", m)),
                    "or": (lambda v, x=x, y=y, t=t, u=u: v[x] == t or v[y] == u, ("or", x, t, y, u)),
                    "both": (lambda v, x=x, y=y, t=t, u=u: v[x] == t and v[y] == u, ("both", x, t, y, u))}[k])
    return out


def knights(r, d):
    n = 3 + d // 2
    st = _truth_statements(r, n, d)
    sol = [v for v in itertools.product((True, False), repeat=n) if all(f(v) == v[i] for i, (f, _) in enumerate(st))]
    need(len(sol) == 1)
    v = sol[0]
    odd = [i for i in range(n) if v.count(v[i]) == 1]
    who = odd[0] if odd and r.random() < .7 else None

    def render(s):
        p = names(s, n)
        T, L, intro = s.choice([
            ("truth-teller", "liar", "On an island every person is either a truth-teller, who always tells the truth, or a liar, who always lies."),
            ("knight", "knave", "In a village everyone is a knight or a knave. Knights always tell the truth and knaves always lie."),
            ("honest robot", "faulty robot", "Every robot in a lab is either honest or faulty. Honest robots only make true statements; faulty robots only make false ones."),
        ])
        w = lambda t: f"a{'n' if (T if t else L)[0] in 'aeiouh' and (T if t else L).startswith('honest') else ''} {T if t else L}"  # noqa: E731

        def say(c):
            k = c[0]
            if k == "is":
                return f"{p[c[1]]} is {w(c[2])}."
            if k == "same":
                return f"{p[c[1]]} and {p[c[2]]} are of {'the same type' if c[3] else 'different types'}."
            if k == "count":
                return f"Exactly {NUM[c[1]]} of us {n} {'is ' + w(True) if c[1] == 1 else f'are {T}s'}."
            return f"{p[c[1]]} is {w(c[2])} {'or' if k == 'or' else 'and'} {p[c[3]]} is {w(c[4])}{', or both' if k == 'or' else ''}."
        text = f"{intro} You meet {join(p)}.\n" + "\n".join(f'{p[i]} says: "{say(c)}"' for i, (_, c) in enumerate(st))
        if who is not None:
            return f"{text}\nExactly one of them is {w(v[who])}. Who is it?", p[who], "name"
        return f"{text}\nHow many of the {n} are {T}s?", str(sum(v)), "integer"
    return render


def culprit(r, d):
    """Exactly k of the statements are true; who did it?"""
    n = 4 + d // 3
    st = []
    for i in range(n):
        a, b = r.sample(range(n), 2)
        st.append(r.choice([(lambda c, a=a: c == a, ("did", a)), (lambda c, a=a: c != a, ("not", a)),
                            (lambda c, a=a, b=b: c in (a, b), ("either", a, b)), (lambda c, i=i: c != i, ("notme", i))]))
    k = r.randint(1, n - 1)
    sol = [c for c in range(n) if sum(f(c) for f, _ in st) == k]
    need(len(sol) == 1)

    def render(s):
        p = names(s, n)
        deed, verb = s.choice([("broke the window", "break the window"), ("ate the last sweet", "eat the last sweet"),
                               ("hid the key", "hide the key"), ("took the notebook", "take the notebook")])
        say = lambda c: {"did": lambda: f"{p[c[1]]} did it.", "not": lambda: f"{p[c[1]]} did not do it.",  # noqa: E731
                         "either": lambda: f"It was {p[c[1]]} or {p[c[2]]}.", "notme": lambda: "I did not do it."}[c[0]]()
        lines = "\n".join(f'{p[i]}: "{say(c)}"' for i, (_, c) in enumerate(st))
        return (f"Exactly one of {join(p)} {deed}. When asked who did it, they say:\n{lines}\nExactly {NUM[k]} of these {NUM[n]} statements "
                f"{'is' if k == 1 else 'are'} true. Who did {verb}?".replace("Who did " + verb, "Who " + deed), p[sol[0]], "name")
    return render


def syllogism(r, d):
    m = 3 if d <= 3 else 4
    regions = list(range(1, 2 ** m))                      # each region = set of categories containing it

    def stmt():
        i, j = r.sample(range(m), 2)
        return (r.choice(["all", "all", "no", "some", "somenot"]), i, j)

    def holds(st, model):
        k, i, j = st
        x = [g for g in model if g >> i & 1]
        if k == "all":
            return all(g >> j & 1 for g in x)
        if k == "no":
            return not any(g >> j & 1 for g in x)
        return any((g >> j & 1) == (k == "some") for g in x)
    prem = [stmt() for _ in range(m - 1)]
    con = [stmt() for _ in range(2)]
    need(len({(min(i, j), max(i, j)) for _, i, j in prem}) == m - 1 and con[0] != con[1])
    need(not any(c in prem for c in con) and len({x for _, i, j in prem for x in (i, j)}) == m)
    banned = set()                                        # regions excluded by universal premises
    for k, i, j in prem:
        for g in regions:
            if g >> i & 1 and ((k == "all" and not g >> j & 1) or (k == "no" and g >> j & 1)):
                banned.add(g)
    free = [g for g in regions if g not in banned]
    need(free)
    ok = [True, True]
    seen = False
    for bits in range(1, 2 ** len(free)):                 # every possible world with non-empty categories
        model = [g for q, g in enumerate(free) if bits >> q & 1]
        cover = 0
        for g in model:
            cover |= g
        if cover != 2 ** m - 1 or not all(holds(p, model) for p in prem):
            continue
        seen = True
        ok = [o and holds(c, model) for o, c in zip(ok, con)]
        if not any(ok):
            break
    need(seen)
    need(any(ok) or r.random() < .08)
    ans = {(1, 1): "both", (1, 0): "I", (0, 1): "II", (0, 0): "neither"}[tuple(map(int, ok))]

    def render(s):
        c = s.sample("poets painters singers doctors swimmers dancers teachers lawyers gardeners chess-players pilots bakers drummers runners".split(), m)
        say = lambda t: {"all": f"All {c[t[1]]} are {c[t[2]]}.", "no": f"No {c[t[1]]} are {c[t[2]]}.", "some": f"Some {c[t[1]]} are {c[t[2]]}.",  # noqa: E731
                         "somenot": f"Some {c[t[1]]} are not {c[t[2]]}."}[t[0]]
        return (f"Statements: {' '.join(map(say, s.sample(prem, len(prem))))}\nConclusions:\nI. {say(con[0])}\nII. {say(con[1])}\nTake the statements as true "
                "even if they seem odd, and assume each group has at least one member. Which conclusions definitely follow? Choose one word "
                "from: I, II, both, neither.", ans, "word")
    return render


def venn(r, d):
    three = d >= 3
    reg = {k: r.randint(2, 12 + 4 * d) for k in (range(8) if three else range(4))}
    tot = sum(reg.values())
    size = lambda f: sum(v for k, v in reg.items() if f(k))  # noqa: E731
    pop = lambda k: bin(k).count("1")  # noqa: E731
    asks = [("none", reg[0]), ("only", reg[1]), ("one", size(lambda k: pop(k) == 1))] + ([("two", size(lambda k: pop(k) == 2))] if three else [])
    ask, ans = r.choice(asks)

    def render(s):
        x = s.choice([["tea", "coffee", "milk"], ["cricket", "football", "hockey"], ["Hindi", "Tamil", "Bengali"], ["physics", "biology", "history"]])
        who = s.choice(["people", "students", "families", "players"])
        t = [f"In a survey of {tot} {who}, " + join(f"{size(lambda k: k >> i & 1)} like {x[i]}" for i in range(3 if three else 2)) + "."]
        t += [f"{size(lambda k: k >> i & 1 and k >> j & 1)} like both {x[i]} and {x[j]}."
              for i, j in (((0, 1), (0, 2), (1, 2)) if three else ((0, 1),))]
        if three:
            t.append(f"{reg[7]} like all three.")
        q = {"none": f"How many like none of {'these' if three else 'the two'}?", "only": f"How many like only {x[0]}?",
             "one": f"How many like exactly one of the{'m' if three else ' two'}?", "two": "How many like exactly two of them?"}[ask]
        return " ".join(t) + " " + q, str(ans), "integer"
    return render


def operators(r, d):
    sym = ["+", "-", "×", "÷"]
    mean = r.sample(sym, 4)
    need(sum(a != b for a, b in zip(sym, mean)) >= 3)
    k = 3 + d // 2
    val = [r.randint(2, 20) for _ in range(k)]
    ops = [r.choice(sym) for _ in range(k - 1)]           # as written
    real = [mean[sym.index(o)] for o in ops]
    expr = "".join(f"F({v})" + ({"×": "*", "÷": "/"}.get(o, o) if o else "") for v, o in zip(val, real + [""]))
    ans = eval(expr, {"F": F})  # noqa: S307 (built above from integers only)
    need(ans.denominator == 1 and abs(ans) < 5000 and "÷" in real)
    text = " ".join(str(v) + (f" {o}" if o else "") for v, o in zip(val, ops + [""]))
    pairs = [f"'{a}' means '{b}'" for a, b in zip(sym, mean)]
    return lambda s: (s.choice([f"In a coded notation, {join(s.sample(pairs, 4))}. Using the usual order of operations (× and ÷ before + and -), find the value of {text}.",
                                f"A faulty calculator mixes up its keys: {join(s.sample(pairs, 4))}. With × and ÷ done before + and -, what does {text} give?"]),
                      str(int(ans)), "integer")


def swaps(r, d):
    n, k = min(7, 3 + (d + 1) // 2), 3 + 2 * d
    holds = list(range(n))
    moves = []
    for _ in range(k):
        a, b = r.sample(range(n), 2)
        if r.random() < .75 or n < 4:
            holds[a], holds[b] = holds[b], holds[a]
            moves.append(("swap", a, b))
        else:
            holds = holds[-1:] + holds[:-1]
            moves.append(("pass", 0, 0))
    t = r.randrange(n)
    back = r.random() < .5

    def render(s):
        p = names(s, n)
        o = s.choice([["red ball", "blue ball", "green ball", "yellow ball", "black ball", "white ball", "pink ball"],
                      ["apple", "banana", "cherry", "guava", "lemon", "mango", "papaya"],
                      ["map", "lamp", "drum", "kite", "book", "clock", "vase"]])
        o = s.sample(o, n)
        art = lambda x: ("an " if x[0] in "aeiou" else "a ") + x  # noqa: E731
        t_ = [f"{join(p)} sit in a circle in this order. At first " + join(f"{a} has {art(b)}" for a, b in zip(p, o)) + "."]
        for kind, a, b in moves:
            t_.append(f"{p[a]} and {p[b]} swap what they are holding." if kind == "swap" else
                      f"Everyone passes what they are holding to the next person in the order above ({p[-1]} passes to {p[0]}).")
        text = " ".join(t_)
        if back:
            return f"{text} Who has the {o[holds[t]]} at the end?", p[t], "name"
        last = o[holds[t]].split()
        ask = f"What colour is the ball {p[t]} has at the end?" if len(last) > 1 else f"What does {p[t]} have at the end?"
        return f"{text} {ask}", last[0], "word"
    return render


def grid(r, d):
    n, m = {1: (3, 2), 2: (4, 2), 3: (4, 2), 4: (5, 2)}.get(d, (4, 3))
    truth = {(0, i): i for i in range(n)}
    for c in range(1, m + 1):
        o = r.sample(range(n), n)
        truth.update({(c, i): o[i] for i in range(n)})
    items = list(truth)
    pool = []
    for a, b in itertools.combinations(items, 2):
        if a[0] != b[0]:
            eq = truth[a] == truth[b]
            pool.append(((a, b), (lambda x, y: x == y) if eq else (lambda x, y: x != y), ("yes" if eq else "no", a, b)))
    pool.sort(key=lambda c: r.random() * (1.3 if c[2][0] == "yes" else .8 if d >= 3 else 1.1))
    doms = {i: ((i[1],) if i[0] == 0 else tuple(range(n))) for i in items}
    chosen = [c[2] for c in unique_clues(doms, [[(c, i) for i in range(n)] for c in range(m + 1)], truth, pool)]
    need(len(chosen) <= 12)
    a = r.choice([i for i in items if i[0]])
    b = next(i for i in items if i[0] == r.choice([0]) and truth[i] == truth[a])
    need(("yes", b, a) not in chosen)
    byname = r.random() < .5

    def render(s):
        lab = [names(s, n)] + [s.sample(x, n) for x in s.sample([
            "red blue green white black yellow".split(), "dog cat parrot rabbit turtle fish".split(), "tea coffee milk juice water lassi".split(),
            "Agra Delhi Pune Kochi Surat Nagpur".split(), "chess tennis hockey cricket carrom badminton".split()], m)]
        kind = {"red": "favourite colour", "dog": "pet", "tea": "drink", "Agra": "home city", "chess": "game"}
        full = {k: v for x in ("red blue green white black yellow", "dog cat parrot rabbit turtle fish", "tea coffee milk juice water lassi",
                               "Agra Delhi Pune Kochi Surat Nagpur", "chess tennis hockey cricket carrom badminton")
                for v in [kind[x.split()[0]]] for k in x.split()}
        K = [None] + [full[x[0]] for x in lab[1:]]
        ref = lambda i: lab[0][i[1]] if i[0] == 0 else f"the person whose {K[i[0]]} is {lab[i[0]][i[1]]}"  # noqa: E731

        def clue(c):
            k, x, y = c
            t = f"{ref(x)}'s {K[y[0]]} is {'' if k == 'yes' else 'not '}{lab[y[0]][y[1]]}." if x[0] == 0 else \
                f"{ref(x)} {'also has' if k == 'yes' else 'does not have'} {lab[y[0]][y[1]]} as {K[y[0]]}."
            return t[0].upper() + t[1:]
        intro = f"{join(s.sample(lab[0], n))} each have a different " + join(f"{k} ({', '.join(sorted(x))})" for k, x in zip(K[1:], lab[1:])) + "."
        text = f"{intro}\n{numbered(s, map(clue, chosen))}\n"
        if byname:
            return f"{text}Whose {K[a[0]]} is {lab[a[0]][a[1]]}?", lab[0][b[1]], "name"
        return f"{text}What is {lab[0][b[1]]}'s {K[a[0]]}?", lab[a[0]][a[1]], "word"
    return render


def floors(r, d):
    n = min(8, 4 + d // 2 + r.randint(0, 1))
    pos = r.sample(range(1, n + 1), n)
    truth = dict(enumerate(pos))
    pool = []
    for a, b in itertools.permutations(range(n), 2):
        g = pos[a] - pos[b]
        if g > 0:
            pool.append(((a, b), lambda x, y: x > y, ("above", a, b)))
        if g == 1:
            pool.append(((a, b), lambda x, y: x - y == 1, ("just", a, b)))
        if g > 1:
            pool.append(((a, b), lambda x, y, g=g: abs(x - y) == g, ("gap", a, b, g - 1)))
        if a < b and abs(g) > 1:
            pool.append(((a, b), lambda x, y: abs(x - y) > 1, ("notadj", a, b)))
    for a in range(n):
        pool.append(((a,), lambda x, p=pos[a] % 2: x % 2 == p, ("par", a, pos[a] % 2)))
        pool.append(((a,), lambda x, p=pos[a]: x == p, ("at", a, pos[a])))
    w = {"at": 2.0, "par": 1.0, "above": .8, "just": .9, "gap": .6, "notadj": .8}
    pool.sort(key=lambda c: r.random() * w[c[2][0]])
    chosen = [c[2] for c in unique_clues({i: tuple(range(1, n + 1)) for i in range(n)}, [list(range(n))], truth, pool)]
    t = r.randrange(n)
    byname = r.random() < .6
    need(("at", t, pos[t]) not in chosen)

    def render(s):
        building = s.random() < .5
        x = names(s, n) if building else s.sample("red blue green white black yellow orange purple grey brown".split(), n)
        nm = (lambda i: x[i]) if building else (lambda i: f"the {x[i]} box")
        lvl = "floor" if building else "position"

        def clue(c):
            a = nm(c[1])
            b = nm(c[2]) if c[0] not in ("par", "at") else None
            v = "lives" if building else "is"
            t_ = {"above": lambda: f"{a} {v} somewhere above {b}.", "just": lambda: f"{a} {v} immediately above {b}.",
                  "gap": lambda: f"There {'is' if c[3] == 1 else 'are'} exactly {NUM[c[3]]} {'floor' if building else 'box'}"
                                 f"{('' if c[3] == 1 else 's' if building else 'es')} between {a} and {b}.",
                  "notadj": lambda: f"{a} and {b} are not on adjacent {lvl}s." if building else f"{a} and {b} do not touch each other.",
                  "par": lambda: f"{a} {v} {'on' if building else 'in'} an {'odd' if c[2] else 'even'}-numbered {lvl}.",
                  "at": lambda: f"{a} {v} {'on' if building else 'in'} {lvl} {c[2]}."}[c[0]]()
            return t_[0].upper() + t_[1:]
        if building:
            intro = f"{NUM[n].capitalize()} people, {join(s.sample(x, n))}, live in a building with {n} floors, one person per floor. The ground-level floor is floor 1."
        else:
            intro = f"{NUM[n].capitalize()} boxes, coloured {join(s.sample(x, n))}, are stacked one on top of another. Position 1 is the bottom."
        text = f"{intro}\n{numbered(s, map(clue, chosen))}\n"
        if byname:
            return (f"{text}Who lives on floor {pos[t]}?", x[t], "name") if building else \
                (f"{text}What is the colour of the box in position {pos[t]}?", x[t], "word")
        return f"{text}{'On which floor does ' + x[t] + ' live' if building else 'In which position is the ' + x[t] + ' box'}?", str(pos[t]), "integer"
    return render


def coins(r, d):
    a, b = r.randint(3, 12 + 5 * d), r.randint(3, 12 + 5 * d)
    x, y = r.choice([(2, 4), (1, 5), (2, 5), (5, 10), (2, 10), (3, 4), (4, 6), (6, 8), (20, 50)])
    ask = r.random() < .5

    def render(s):
        t, u = a + b, a * x + b * y
        forms = [f"A box has {t} notes, some of ₹{x} and the rest of ₹{y}, worth ₹{u} in all. How many ₹{x if ask else y} notes are there?",
                 f"A hall has {t} tables. Some seat {x} people and the others seat {y}; together they seat {u}. How many tables seat {x if ask else y} people?",
                 f"In a quiz of {t} questions, easy ones carry {x} marks and hard ones carry {y} marks. The total is {u} marks. How many {'easy' if ask else 'hard'} questions are there?"]
        if (x, y) == (2, 4):
            forms.append(f"A farm has hens and goats. There are {t} heads and {u} legs. How many {'hens' if ask else 'goats'} are there?")
        return s.choice(forms), str(a if ask else b), "integer"
    return render


def analogy(r, d):
    a, b, c = r.randint(0, 1 + d // 3), r.randint(-3, 9), r.randint(-9, 12)
    need((a or b) and (a, b, c) != (0, 1, 0))
    x = r.sample(range(2, 12 + d), 4)
    f = [a * v * v + b * v + c for v in x]
    need(min(f) >= 0)                                     # three pairs fix any rule a*n^2 + b*n + c
    return lambda s: (s.choice(["The same rule turns the first number of each pair into the second: ", "A machine applies one rule to every number: "])
                      + ", ".join(f"{p} → {q}" for p, q in zip(x[:3], f)) + f". What does {x[3]} become?", str(f[3]), "integer")


# ==== held-out types: GATE chooses the recipe, AUDIT is opened once =========================================
def machine(r, d):
    n = 5 + d // 2
    v = r.sample(range(11, 99), n)
    cur, k = v[:], r.randint(2, n - 2)
    hi, left = r.random() < .5, r.random() < .5
    todo = sorted(v, reverse=hi)
    for x in todo[:k]:
        cur.remove(x)
        cur = [x] + cur if left else cur + [x]
    i = r.randrange(n)
    return lambda s: (f"{s.choice(['A sorting machine', 'A number-arranging device'])} is given the line {' '.join(map(str, v))}. In every step it takes the "
                      f"{'largest' if hi else 'smallest'} number that has not been moved yet and puts it at the {'left' if left else 'right'} end of the line; "
                      f"the other numbers keep their order. Which number is {ORD[i + 1]} from the left after step {k}?", str(cur[i]), "integer")


def dice(r, d):
    opp = r.sample(range(6), 6)                           # faces opp[0]-opp[1], opp[2]-opp[3], opp[4]-opp[5]
    pair = {opp[i]: opp[i ^ 1] for i in range(6)}
    k = 2 + (d >= 3)
    views = [[r.choice(opp[j:j + 2]) for j in (0, 2, 4)] for _ in range(k)]
    fits = []
    for q in itertools.permutations(range(1, 6)):         # all 15 ways to pair the faces
        if q[1] < q[2] and q[3] < q[4] and q[1] < q[3]:
            m = [(0, q[0]), (q[1], q[2]), (q[3], q[4])]
            if all(not (a in w and b in w) for w in views for a, b in m):
                fits.append({**dict(m), **{b: a for a, b in m}})
    t = r.randrange(6)
    need(len({m[t] for m in fits}) == 1 and any(t in w for w in views))

    def render(s):
        lab, kind, at = s.choice([(["1", "2", "3", "4", "5", "6"], "the numbers", "integer"), (list("ABCDEF"), "the letters", "name"),
                                  (["red", "blue", "green", "white", "black", "yellow"], "the colours", "word")])
        lab = s.sample(lab, 6)
        vs = "; ".join(f"view {i}: {', '.join(lab[j] for j in s.sample(w, 3))}" for i, w in enumerate(views, 1))
        return (f"The six faces of a cube carry {kind} {join(sorted(lab))}, one each. The cube is seen from different corners, and each view shows the three faces "
                f"that meet at that corner: {vs}. What is on the face opposite {lab[t]}?", lab[pair[t]], at)
    return render


def tournament(r, d):
    n = 4 + d // 2
    w, dr = r.choice([(2, 1), (3, 1)])
    pts = [0] * n
    draws = 0
    for a, b in itertools.combinations(range(n), 2):
        x = r.random()
        if x < .25:
            pts[a] += dr
            pts[b] += dr
            draws += 1
        else:
            pts[a if x < .6 else b] += w
    need(draws)
    if w == 3 and r.random() < .5:
        return lambda s: (f"{n} teams play a league in which every team meets every other team once. A win gives 3 points, a draw gives 1 point to each side and a loss gives 0. "
                          f"At the end the points of all teams add up to {sum(pts)}. How many matches were drawn?", str(draws), "integer")
    t = r.randrange(n)
    extra = f" {draws} match{'es were' if draws > 1 else ' was'} drawn." if w == 3 else ""

    def render(s):
        p = names(s, n)
        rest = join(f"{p[i]} {pts[i]}" for i in range(n) if i != t)
        return (f"{join(p)} play a chess league in which everyone plays everyone else exactly once. A win gives {w} points, a draw gives 1 point to each player and a loss "
                f"gives 0.{extra} The final points are: {rest}. How many points does {p[t]} have?", str(pts[t]), "integer")
    return render


def odd_one(r, d):
    prime = lambda n: n > 1 and all(n % i for i in range(2, math.isqrt(n) + 1))  # noqa: E731
    props = [prime, lambda n: math.isqrt(n) ** 2 == n, lambda n: round(n ** (1 / 3)) ** 3 == n, lambda n: str(n) == str(n)[::-1]]
    props += [lambda n, k=k: n % k == 0 for k in (2, 3, 4, 5, 6, 7, 8, 9, 11, 13)]
    props += [lambda n, k=k: sum(map(int, str(n))) == k for k in range(5, 16)]
    props += [lambda n: n % 2 == 1]
    main = r.choice(props[:3] + props[8:14] + props[14:-1])
    yes = [n for n in range(10, 400) if main(n)]
    no = [n for n in range(10, 400) if not main(n)]
    need(len(yes) >= 5)
    xs = r.sample(yes, 4 + (d > 2)) + [r.choice(no)]
    odd = set()
    for p in props:                                       # no other simple property may single out another number
        for g in (True, False):
            hit = [x for x in xs if p(x) == g]
            if len(hit) == 1:
                odd.add(hit[0])
    need(odd == {xs[-1]})
    return lambda s: (f"{s.choice(['All but one of these numbers share a property', 'Four or more of these numbers belong together and one does not'])}: "
                      f"{', '.join(map(str, s.sample(xs, len(xs))))}. Which number is the odd one out?", str(xs[-1]), "integer")


def balance(r, d):
    k = 2 + (d >= 3) + (d >= 5)
    f = [r.randint(2, 5) for _ in range(k)]
    val = [math.prod(f[i:]) for i in range(k + 1)]
    q = [r.randint(1, 4) for _ in range(k)]
    ans = sum(a * b for a, b in zip(q, val))

    def render(s):
        x = s.choice([["star", "moon", "circle", "square", "dot"], ["melon", "mango", "apple", "plum", "berry"], ["brick", "stone", "shell", "bead", "pin"]])
        pl = lambda w, n: w if n == 1 else w[:-1] + "ies" if w.endswith("y") else w + "es" if w.endswith("ch") else w + "s"  # noqa: E731
        rules = [f"1 {x[i]} weighs the same as {f[i]} {pl(x[i + 1], f[i])}." for i in range(k)]
        return (f"On a balance, {' '.join(s.sample(rules, k))} How many {pl(x[k], 2)} balance " + join(f"{a} {pl(x[i], a)}" for i, a in enumerate(q)) + "?",
                str(ans), "integer")
    return render


def matrix(r, d):
    R = range(-3, 4)
    a, b, c = r.choice([1, 2, 3, -1]), r.choice([1, 2, 3, -1]), r.choice(R) if d >= 3 else 0
    mul = r.random() < .3
    f = lambda x, y, q: q[0] * x * y + q[3] if q[4] else q[0] * x + q[1] * y + q[3]  # noqa: E731
    rule = (a, b, 0, c, mul)
    rows = [(r.randint(2, 14), r.randint(2, 14)) for _ in range(3 + (d >= 3))]
    out = [f(x, y, rule) for x, y in rows]
    need(min(out) > 0 and len(set(rows)) == len(rows))
    fits = [q for q in itertools.product(range(-4, 5), range(-4, 5), (0,), range(-12, 13), (False, True))
            if all(f(x, y, q) == z for (x, y), z in zip(rows[:-1], out))]
    need(all(f(*rows[-1], q) == out[-1] for q in fits))
    t = "\n".join(f"{x} | {y} | {z}" for (x, y), z in zip(rows, [*map(str, out[:-1]), "?"]))
    return lambda s: (f"{s.choice(['In this table the third number of every row follows from the first two by the same rule.', 'Every row of the grid obeys one hidden rule.'])}\n{t}\n"
                      "Which number replaces the question mark?", str(out[-1]), "integer")


def elimination(r, d):
    n, k = 5 + d, r.randint(2, 4)
    ring, i, gone = list(range(n)), 0, []
    while len(ring) > 1:
        i = (i + k - 1) % len(ring)
        gone.append(ring.pop(i))
    ask = r.choice(["last", "nth"])
    j = r.randrange(1, n - 1)
    w = ring[0] if ask == "last" else gone[j]

    def render(s):
        p = names(s, n)
        return (f"{join(p)} stand in a circle in this order. Counting starts with {p[0]} as 1 and goes round in the same order; every {ORD[k]} person counted leaves the circle, and "
                "counting starts again from 1 with the next person still standing. " + ("Who is the last one left?" if ask == "last" else f"Who is the {ORD[j + 1]} person to leave?"), p[w], "name")
    return render


def lights(r, d):
    n = 6 + 3 * d
    ks = r.sample(range(2, 8), 2 + (d >= 3))
    on = [False] * (n + 1)
    for k in ks:
        for i in range(k, n + 1, k):
            on[i] = not on[i]
    return lambda s: (f"{n} {s.choice(['lamps', 'doors', 'switches'])} numbered 1 to {n} are all off at first. ".replace("doors numbered", "electric doors numbered")
                      + " ".join(f"{p} flips every {nth(k)} one ({k}, {2 * k}, ...)." for p, k in zip(names(s, len(ks)), ks))
                      + " Flipping turns an off one on and an on one off. How many are on at the end?", str(sum(on)), "integer")


def clock_mirror(r, d):
    h, m = r.randint(1, 11), r.randrange(1, 60)
    t = (720 - h * 60 - m) % 720
    add = r.randint(1, 20) * 5 if d >= 3 else 0
    u = (t + add) % 720
    f = lambda x: f"{x // 60 or 12:02d}:{x % 60:02d}"  # noqa: E731
    return lambda s: (f"{s.choice(['A clock with no numbers', 'An analogue clock'])} seen in a mirror appears to show {h:02d}:{m:02d}. "
                      + (f"What time will the real clock show {add} minutes later?" if add else "What is the real time?")
                      + " Use 12-hour clock times from 01:00 to 12:59.", f(u), "time")


TRAIN = {f.__name__: f for f in (ranking, class_rank, knights, culprit, syllogism, venn, operators, swaps, grid, floors, coins, analogy)}
GATE = {f.__name__: f for f in (machine, dice, tournament, odd_one, balance, matrix, elimination)}
AUDIT = {f.__name__: f for f in (lights, clock_mirror)}
OTHER = {**TRAIN, **GATE, **AUDIT}

# Reasoning Gym (Apache-2.0) types whose answers are one short value: name -> answer type
RG_TRAIN = {"leg_counting": "integer", "letter_counting": "integer", "needle_haystack": "name", "self_reference": "integer",
            "base_conversion": "sequence", "gcd": "integer"}
RG_GATE = {"aiw": "integer", "color_cube_rotation": "word", "string_manipulation": "sequence"}
RG_AUDIT = {"time_intervals": "time", "count_bits": "integer"}


def rg_items(name, n, seed):
    """(question, answer, answer_type) triples from Reasoning Gym."""
    import sys
    import types
    try:
        import pycosat  # noqa: F401
    except ImportError:                                   # only needed by types we do not use
        sys.modules["pycosat"] = types.ModuleType("pycosat")
    import reasoning_gym
    at = {**RG_TRAIN, **RG_GATE, **RG_AUDIT}[name]
    for it in reasoning_gym.create_dataset(name, size=n, seed=seed):
        a = str(it["answer"])
        if len(a) <= 64 and (at != "time" or len(a) == 5):
            yield it["question"].strip(), a, at

