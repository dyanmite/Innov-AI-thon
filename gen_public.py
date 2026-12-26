"""Generators for the 8 public puzzle families, built to go beyond the released difficulty (levels 4-8)."""
from __future__ import annotations

import datetime as dt
import itertools
import math
from fractions import Fraction as F

from gen_core import (DAYS, FEMALE, MALE, NUM, ORD, Retry, dec, join, names, need, nth, numbered, unique_clues)


# ---- seating -----------------------------------------------------------------------------------------------
def seating(r, d):
    n = {1: 5, 2: 6, 3: 7, 4: 7, 5: 8, 6: 8, 7: 9}.get(d, 9)
    circle = r.random() < 0.5
    outward = circle and d >= 5 and r.random() < 0.4
    step = (-1 if outward else 1) if circle else -1       # seat change for "one place to the left"
    seats = list(range(n))                                # row: 0 = left end; circle: clockwise from above
    order = seats[:]
    r.shuffle(order)
    if circle:
        order = [(x - order[0]) % n for x in order]       # person 0 pinned to seat 0
    truth = dict(enumerate(order))

    def left(a, b, k):                                    # a is k places to the left of b
        return (a - b - k * step) % n == 0 if circle else b - a == k

    def dist(a, b):
        x = abs(a - b)
        return min(x, n - x) if circle else x

    pool = []
    for a, b in itertools.permutations(range(n), 2):
        ta, tb = truth[a], truth[b]
        for k in (1, 2, 3):
            if left(ta, tb, k):
                pool.append(((a, b), lambda x, y, k=k: left(x, y, k), ("L", a, b, k)))
            if left(tb, ta, k):
                pool.append(((a, b), lambda x, y, k=k: left(y, x, k), ("R", a, b, k)))
        if not circle and tb > ta:
            pool.append(((a, b), lambda x, y: x < y, ("someL", a, b)))
            pool.append(((b, a), lambda x, y: x > y, ("someR", b, a)))
        if a < b:
            if dist(ta, tb) == 1:
                pool.append(((a, b), lambda x, y: dist(x, y) == 1, ("adj", a, b)))
            else:
                pool.append(((a, b), lambda x, y: dist(x, y) != 1, ("notadj", a, b)))
            if not circle and abs(ta - tb) >= 3:
                pool.append(((a, b), lambda x, y, g=abs(ta - tb): abs(x - y) == g, ("gap", a, b, abs(ta - tb) - 1)))
            if circle and n % 2 == 0 and dist(ta, tb) == n // 2:
                pool.append(((a, b), lambda x, y: dist(x, y) == n // 2, ("opp", a, b)))
            for c in range(n):
                if c not in (a, b) and dist(ta, truth[c]) == 1 == dist(tb, truth[c]):
                    pool.append(((a, b, c), lambda x, y, z: dist(x, z) == 1 == dist(y, z), ("mid", c, a, b)))
    if not circle:
        for a in range(n):
            t = truth[a]
            pool.append(((a,), lambda x, t=t: x == t, ("pos", a, t)))
            if t in (0, n - 1):
                pool.append(((a,), lambda x: x in (0, n - 1), ("end", a)))
            else:
                pool.append(((a,), lambda x: x not in (0, n - 1), ("notend", a)))
    # Harder levels prefer weak/relative clues, so more of them have to be combined.
    weight = {"pos": .2, "L": .7, "R": .7, "mid": .8} if d <= 3 else \
        {"pos": 2.5, "end": 1.0, "L": 1.1, "R": 1.1, "mid": 1.0, "notend": .8, "notadj": .7, "someL": .6, "someR": .6,
         "gap": .5, "adj": .5, "opp": .7}
    pool.sort(key=lambda c: r.random() * weight.get(c[2][0], 1))
    domains = {i: ((0,) if circle and i == 0 else tuple(seats)) for i in range(n)}
    chosen = [c[2] for c in unique_clues(domains, [list(range(n))], truth, pool)]
    at = {s: p for p, s in truth.items()}
    kinds = ["L", "R", "count"] + (["opp"] if circle and n % 2 == 0 else []) + ([] if circle else ["fromL", "fromR"])
    ask, k = r.choice(kinds), r.choice((1, 2, 3))
    x, y = r.sample(range(n), 2)
    given = {(c[0], *c[1:]) for c in chosen}
    if ask in "LR":
        t = truth[x] + (step if ask == "L" else -step) * k
        t = t % n if circle else t
        need(t in at)
        ans = at[t]
        need(not given & {(ask, ans, x, k), ("R" if ask == "L" else "L", x, ans, k)})
    elif ask == "opp":
        ans = at[(truth[x] + n // 2) % n]
        need(("opp", min(x, ans), max(x, ans)) not in given)
    elif ask in ("fromL", "fromR"):
        ans = at[k - 1 if ask == "fromL" else n - k]
        need(not any(c[0] == "pos" and c[1] == ans for c in chosen))
    else:
        side = r.choice((1, -1))                          # circle: count towards left (+) or right (-)
        ans = (truth[y] - truth[x]) * step * side % n - 1 if circle else abs(truth[x] - truth[y]) - 1
        need(ans > 0)

    def render(s):
        p = names(s, n)
        w = {1: ["immediately", "just"], 2: ["second"], 3: ["third"]}

        def clue(c):
            t = c[0]
            a = [p[c[1]]] if t in ("pos", "end", "notend") else [p[i] for i in c[1:3]]
            sit = s.choice(["sits", "is seated"])
            if t in "LR":
                side, q = ("left" if t == "L" else "right"), s.choice(w[c[3]])
                return s.choice([f"{a[0]} {sit} {q} to the {side} of {a[1]}.", f"{a[0]} {sit} {q} to {a[1]}'s {side}."])
            if t == "pos":
                l, rr = c[2] + 1, n - c[2]
                end, q = ("left", l) if l <= rr else ("right", rr)
                return (f"{a[0]} {sit} at the extreme {end} end of the row." if q == 1 else
                        s.choice([f"{a[0]} {sit} {ORD[q]} from the {end} end.",
                                  f"{a[0]} occupies the {ORD[q]} seat from the {end} end."]))
            return {
                "someL": lambda: f"{a[0]} {sit} somewhere to the left of {a[1]}.",
                "someR": lambda: f"{a[0]} {sit} somewhere to the right of {a[1]}.",
                "adj": lambda: s.choice([f"{a[0]} and {a[1]} sit next to each other.",
                                         f"{a[0]} is an immediate neighbour of {a[1]}."]),
                "notadj": lambda: s.choice([f"{a[0]} and {a[1]} are not neighbours.",
                                            f"{a[0]} does not sit next to {a[1]}."]),
                "gap": lambda: s.choice([f"Exactly {NUM[c[3]]} people sit between {a[0]} and {a[1]}.",
                                         f"There are exactly {NUM[c[3]]} people between {a[0]} and {a[1]}."]),
                "opp": lambda: f"{a[0]} sits directly opposite {a[1]}.",
                "mid": lambda: s.choice([f"{p[c[1]]} sits between {p[c[2]]} and {p[c[3]]}, next to both of them.",
                                         f"{p[c[2]]} and {p[c[3]]} are the two immediate neighbours of {p[c[1]]}."]),
                "end": lambda: s.choice([f"{a[0]} occupies an end seat.", f"{a[0]} sits at one of the two ends of the row."]),
                "notend": lambda: f"{a[0]} does not sit at either end of the row.",
            }[t]()

        who, order_ = s.choice(["friends", "colleagues", "students", "cousins", "players", "delegates"]), s.sample(p, n)
        cap = NUM[n].capitalize()
        if circle:
            face = "facing away from the centre" if outward else "facing the centre"
            intro = s.choice([
                f"{cap} {who}, {join(order_)}, are sitting around a circular table, equally spaced and all {face}.",
                f"{cap} {who}, {join(order_)}, sit around a round table for a discussion, evenly spaced and {face}."])
            intro += (f" Left and right are from each person's own point of view as they sit {face}. 'Second to the left "
                      "of X' means two seats away on X's left, with exactly one person in between (similarly for third, "
                      "and for the right).")
        else:
            intro = s.choice([
                f"{cap} {who}, {join(order_)}, are sitting in a row of {n} seats, all facing {s.choice(['north', 'south'])}.",
                f"{cap} {who}, {join(order_)}, stand in a queue-like line side by side, all facing the camera."])
            intro += (" Left and right are from the point of view of the people in the row, so the left end of the row is "
                      "the end on their left. 'Second to the left of X' means two places away on X's left.")
        if ask in "LR":
            q = f"Who sits {s.choice(w[k]) if k > 1 else 'immediately'} to the {'left' if ask == 'L' else 'right'} of {p[x]}?"
        elif ask == "opp":
            q = f"Who sits directly opposite {p[x]}?"
        elif ask in ("fromL", "fromR"):
            end = "left" if ask == "fromL" else "right"
            q = f"Who is at the extreme {end} end of the row?" if k == 1 else f"Who is {ORD[k]} from the {end} end?"
        elif circle:
            q = (f"Counting from {p[x]} towards {p[x]}'s {'left' if side == 1 else 'right'}, how many people sit between "
                 f"{p[x]} and {p[y]}?")
        else:
            q = f"How many people are there between {p[x]} and {p[y]}?"
        text = f"{intro}\n\n{numbered(s, map(clue, chosen))}\n\n{q}"
        return (text, str(ans), "integer") if ask == "count" else (text, p[ans], "name")

    return render


# ---- scheduling --------------------------------------------------------------------------------------------
THEMES = [  # (people, person has.., event noun, attribute 1 phrase, values, attribute 2 values = places)
    ("candidates", "interview", "interviews for the {} role", "Accountant Analyst Architect Consultant Designer Engineer Manager Tester Writer"),
    ("students", "exam", "writes the {} exam", "Biology Chemistry Economics English Geography Hindi History Mathematics Physics"),
    ("friends", "class", "attends the {} class", "Chess Dance Drama Guitar Karate Painting Pottery Swimming Yoga"),
    ("managers", "meeting", "holds the {} meeting", "Audit Budget Hiring Marketing Planning Product Sales Security Training"),
    ("doctors", "shift", "covers the {} shift", "Cardiology Dental Emergency Neurology Orthopaedics Paediatrics Radiology Surgery"),
    ("musicians", "concert", "plays the {} concert", "Cello Flute Guitar Harp Piano Sitar Tabla Veena Violin"),
]
CITY = "Agra Bhopal Chennai Delhi Hyderabad Indore Jaipur Kochi Kolkata Lucknow Mumbai Nagpur Pune Surat".split()


def scheduling(r, d):
    n = {1: 4, 2: 5, 3: 5, 4: 6, 5: 6, 6: 7}.get(d, 7)
    cats = 2 if d <= 2 or (d == 4 and r.random() < .5) else 3
    truth = {}
    for c in range(cats):
        o = list(range(n))
        r.shuffle(o)
        truth.update({(c, i): o[i] for i in range(n)})
    items = list(truth)
    pool = []
    for a, b in itertools.permutations(items, 2):
        x = truth[a] - truth[b]
        if x == 0 and a < b:
            pool.append(((a, b), lambda u, v: u == v, ("same", a, b)))
        if x == 1:
            pool.append(((a, b), lambda u, v: u - v == 1, ("after1", a, b)))
        if x == -1:
            pool.append(((a, b), lambda u, v: v - u == 1, ("before1", a, b)))
        if x < 0:
            pool.append(((a, b), lambda u, v: u < v, ("before", a, b)))
        if x > 0:
            pool.append(((a, b), lambda u, v: u > v, ("after", a, b)))
        if abs(x) == 1 and a < b:
            pool.append(((a, b), lambda u, v: abs(u - v) == 1, ("consec", a, b)))
        if abs(x) >= 2 and a < b:
            pool.append(((a, b), lambda u, v, g=abs(x): abs(u - v) == g, ("gap", a, b, abs(x) - 1)))
        if x and a < b and a[0] != b[0]:
            pool.append(((a, b), lambda u, v: u != v, ("diff", a, b)))
    for a in items:
        pool.append(((a,), lambda u, t=truth[a]: u == t, ("on", a, truth[a])))
        for t in range(n):
            if t != truth[a]:
                pool.append(((a,), lambda u, t=t: u != t, ("noton", a, t)))
    hard = {"on": 2.2, "noton": 1.0, "same": .55, "after1": .7, "before1": .7, "before": .8, "after": .8, "consec": .7,
            "gap": .7, "diff": 1.1}
    easy = {"on": .3, "same": .3, "after1": .5, "before1": .5}
    pool.sort(key=lambda c: r.random() * (easy if d <= 3 else hard).get(c[2][0], 1.2))
    doms = {i: tuple(range(n)) for i in items}
    chosen = [c[2] for c in unique_clues(doms, [[(c, i) for i in range(n)] for c in range(cats)], truth, pool)]
    ask = r.choice(["day", "item", "cross"])
    a = r.choice(items)
    c2 = r.choice([c for c in range(cats) if c != a[0]])
    b = next(i for i in items if i[0] == c2 and truth[i] == truth[a])
    need(not any((c[0] == "on" and c[1] == a and ask != "cross") or
                 (c[0] == "same" and set(c[1:]) == {a, b} and ask == "cross") for c in chosen))

    def render(s):
        ppl, ev, does, vals = s.choice(THEMES)
        lab = [names(s, n), s.sample(vals.split(), n), s.sample(CITY, n)]

        def ref(i):
            v = lab[i[0]][i[1]]
            return [f"{v}'s {ev}", f"the {v} {ev}", f"the {ev} in {v}"][i[0]]

        def clue(c):
            t, x = c[0], ref(c[1])
            up = x[0].upper() + x[1:]
            if t == "on":
                return f"{up} is on {DAYS[c[2]]}."
            if t == "noton":
                return f"{up} is not on {DAYS[c[2]]}."
            y = ref(c[2])
            if t in ("same", "diff"):
                p, q = sorted(c[1:3])
                pv, qv = lab[p[0]][p[1]], lab[q[0]][q[1]]
                no = t == "diff"
                if p[0] == 0:
                    if q[0] == 1:
                        verb = does.format(qv)
                        return f"{pv} is not the one who {verb}." if no else f"{pv} {verb}."
                    return f"{pv}'s {ev} is {'not ' if no else ''}in {qv}."
                return f"The {pv} {ev} is {'not ' if no else ''}in {qv}."
            return up + {
                "after1": f" is on the day immediately after {y}.", "before1": f" is on the day immediately before {y}.",
                "before": s.choice([f" is on an earlier day than {y}.", f" is some time before {y}."]),
                "after": f" is on a later day than {y}.", "consec": f" and {y} are on consecutive days.",
                "gap": f" and {y} have exactly {NUM[c[3]] if t == 'gap' else ''} day{'s' if t == 'gap' and c[3] > 1 else ''} between them.",
            }[t]

        span = f"the {NUM[n]} days from Monday to {DAYS[n - 1]}"
        people = join(s.sample(lab[0], n))
        intro = s.choice([f"{NUM[n].capitalize()} {ppl}, {people}, each have one {ev} this week, one per day, on {span}.",
                          f"This week {people} each have exactly one {ev}. No two of them are on the same day, and they are on {span}."])
        intro += f" The {ev} types are all different: {join(sorted(lab[1]))}."
        if cats == 3:
            intro += f" Each {ev} is in a different city: {join(sorted(lab[2]))}."
        intro += ('\nIn the clues, "earlier/later/before" means on any earlier or later day, not necessarily the adjacent one; '
                  '"immediately after/before" means the very next/previous day; "consecutive days" may be in either order.')
        if ask == "day":
            q, ans, at = f"On which day is {ref(a)}?", DAYS[truth[a]], "day"
        elif ask == "item":
            q = [f"Whose {ev} is on {DAYS[truth[a]]}?", f"Which type of {ev} is on {DAYS[truth[a]]}?",
                 f"In which city is the {DAYS[truth[a]]} {ev}?"][a[0]]
            ans, at = lab[a[0]][a[1]], "name" if a[0] == 0 else "word"
        else:
            v = lab[a[0]][a[1]]
            src = [f"{v}'s {ev}", f"the {v} {ev}", f"the {ev} in {v}"][a[0]]
            q = [f"Who has {src}?", f"What type of {ev} is {src}?", f"In which city is {src}?"][b[0]]
            ans, at = lab[b[0]][b[1]], "name" if b[0] == 0 else "word"
        return f"{intro}\nClues:\n{numbered(s, map(clue, chosen))}\n{q}", ans, at

    return render


# ---- blood relations ---------------------------------------------------------------------------------------
RELATIONS = ("father mother son daughter brother sister grandfather grandmother grandson granddaughter uncle aunt nephew "
             "niece husband wife cousin father-in-law mother-in-law son-in-law daughter-in-law brother-in-law "
             "sister-in-law").split()


class Family:
    """Closed-world family built from facts (a, rel, b) = "a is b's rel". Contradictions raise Retry."""

    def __init__(self, facts):
        self.sex, self.up = {}, {}
        self.par, self.own = {}, {}                       # person -> couple id (as child / as spouse)
        self.n = 0
        for a, rel, b in facts:
            for p in (a, b):
                if p is not None and p not in self.par:
                    self.par[p], self.own[p] = self.new(), self.new()
            if rel in ("male", "female"):
                self.set_sex(a, rel[0])
                continue
            if rel != "child":
                self.set_sex(a, "m" if rel in ("father", "son", "brother", "husband") else "f")
            if rel in ("father", "mother"):
                self.merge(self.own[a], self.par[b])
            elif rel in ("son", "daughter", "child"):
                self.merge(self.par[a], self.own[b])
            elif rel in ("brother", "sister"):
                self.merge(self.par[a], self.par[b])
            else:
                self.set_sex(b, "f" if rel == "husband" else "m")
                self.merge(self.own[a], self.own[b])
        for c in {self.find(c) for c in self.own.values()}:
            m = self.members(c)
            need(len(m) <= 2)
            if len(m) == 2:                               # spouses fix each other's sex
                for x, y in (m, m[::-1]):
                    if x in self.sex:
                        self.set_sex(y, "f" if self.sex[x] == "m" else "m")
        for p in self.par:                                # nobody is their own ancestor or married to a sibling
            seen, todo = set(), [p]
            while todo:
                for q in self.parents(todo.pop()):
                    need(q != p)
                    if q not in seen:
                        seen.add(q)
                        todo.append(q)
            need(not set(self.spouse(p)) & (set(self.siblings(p)) | seen))

    def new(self):
        self.n += 1
        self.up[self.n] = self.n
        return self.n

    def find(self, x):
        while self.up[x] != x:
            x = self.up[x]
        return x

    def merge(self, a, b):
        self.up[self.find(a)] = self.find(b)

    def set_sex(self, p, x):
        need(self.sex.setdefault(p, x) == x)

    def members(self, c):
        return [p for p in self.own if self.find(self.own[p]) == c]

    def parents(self, p):
        return self.members(self.find(self.par[p]))

    def spouse(self, p):
        return [q for q in self.members(self.find(self.own[p])) if q != p]

    def siblings(self, p):
        return [q for q in self.par if q != p and self.find(self.par[q]) == self.find(self.par[p])]

    def children(self, p):
        return [q for q in self.par if self.find(self.par[q]) == self.find(self.own[p])]

    def relations(self, a, b):
        """All words w such that "a is b's w" holds."""
        P, S, C, H = self.parents, self.siblings, self.children, self.spouse
        two = lambda f, g: {z for y in f for z in g(y)}  # noqa: E731
        sets = {
            ("father", "mother"): P(b), ("son", "daughter"): C(b), ("brother", "sister"): S(b), ("husband", "wife"): H(b),
            ("grandfather", "grandmother"): two(P(b), P), ("grandson", "granddaughter"): two(C(b), C),
            ("uncle", "aunt"): two(P(b), S) | two(two(P(b), S), H),
            ("nephew", "niece"): two(S(b), C) | two(two(H(b), S), C),
            ("cousin", "cousin"): two(two(P(b), S), C),
            ("father-in-law", "mother-in-law"): two(H(b), P), ("son-in-law", "daughter-in-law"): two(C(b), H),
            ("brother-in-law", "sister-in-law"): two(H(b), S) | two(S(b), H) | two(two(H(b), S), H),
        }
        out = set()
        for (m, f), who in sets.items():
            if a in who:
                if m == f:
                    out.add(m)
                else:
                    need(a in self.sex)
                    out.add(m if self.sex[a] == "m" else f)
        return out


def blood(r, d):
    steps = {1: 2, 2: 3, 3: 4}.get(d, d + 1)
    words = "father mother son daughter brother sister husband wife".split()
    facts, people = [], [0]
    for i in range(1, steps + 1):                         # grow a chain 0 - 1 - 2 - ... with a few side branches
        anchor = people[-1] if r.random() < .8 else r.choice(people)
        rel = r.choice(words)
        facts.append((i, rel, anchor) if r.random() < .5 else (anchor, rel, i))
        people.append(i)
    fam = Family(facts)
    pairs = list(itertools.permutations(people, 2))
    r.shuffle(pairs)

    def hops(a, b):
        front, seen, k = {a}, {a}, 0
        while b not in front:
            front = {y for x, _, z in facts for y in ((z,) if x in front else ()) + ((x,) if z in front else ())} - seen
            need(front)
            seen |= front
            k += 1
        return k

    extra, best = [], None
    for a, b in pairs:
        f2 = fam
        ex = []
        if a not in fam.sex:
            ex = [(a, r.choice(["male", "female"]), None)]
            f2 = Family(facts + ex)
        rel = f2.relations(a, b)
        if len(rel) == 1 and hops(a, b) >= min(steps - 1, 5):
            best, extra = (a, b, rel.pop()), ex
            break
    need(best)
    a, b, ans = best
    full = Family(facts + extra)

    def render(s):
        nm = {}
        pool = {"m": s.sample(MALE, 12), "f": s.sample(FEMALE, 12)}
        for p in people:
            nm[p] = pool[full.sex.get(p) or s.choice("mf")].pop()

        def say(f):
            x, rel, y = f
            if rel in ("male", "female"):
                return f"{nm[x]} is {rel}."
            forms = [f"{nm[x]} is {nm[y]}'s {rel}.", f"{nm[x]} is the {rel} of {nm[y]}."]
            if rel in ("son", "daughter", "brother", "sister"):
                forms.append(f"{nm[y]} has a {rel} named {nm[x]}.")
            return s.choice(forms)

        body = [say(f) for f in facts + extra]
        s.shuffle(body)
        intro = s.choice(["Read the following facts about a family.", "In a family, the following is known.",
                          "Consider these statements about the members of a joint family.",
                          "At a wedding, a guest learns the following about the people present.",
                          "A village record says the following."])
        q = s.choice([f"How is {nm[a]} related to {nm[b]}?", f"What is {nm[a]} to {nm[b]}?",
                      f"Which relation does {nm[a]} bear to {nm[b]}?"])
        text = (f"{intro} {' '.join(body)} Assume every marriage is between a man and a woman, nobody has married more than "
                "once, there are no step- or half-relations, and there are no family links other than those implied by the "
                f"statements. {q} Complete the sentence \"{nm[a]} is {nm[b]}'s ____.\" Choose one word from: "
                f"{', '.join(RELATIONS)}.")
        return text, ans, "word"

    return render


# ---- direction sense ---------------------------------------------------------------------------------------
COMPASS = ["North", "North-East", "East", "South-East", "South", "South-West", "West", "North-West"]
VEC = {0: (0, 1), 2: (1, 0), 4: (0, -1), 6: (-1, 0)}


def compass_of(x, y):
    need(x or y)
    return COMPASS[{(0, 1): 0, (1, 1): 1, (1, 0): 2, (1, -1): 3, (0, -1): 4, (-1, -1): 5, (-1, 0): 6, (-1, 1): 7}[
        ((x > 0) - (x < 0), (y > 0) - (y < 0))]]


def direction(r, d):
    if r.random() < .25:                                  # pure turning
        h0 = h = r.randrange(8)
        turns = []
        for _ in range(d + 3):
            a, cw = r.choice([45, 90, 135, 180, 225, 270]), r.random() < .5
            turns.append((a, cw))
            h = (h + (a if cw else -a) // 45) % 8

        def render_turn(s):
            p = names(s, 1)[0]
            who, verb = s.choice([(p, "turns"), ("A robot", "rotates"), ("A ship", "swings"), (p, "turns")])
            ref = who if who == p else who.replace("A ", "The ")
            text = f"{who} is {'standing and ' if who == p else ''}facing {COMPASS[h0]}. "
            text += " ".join(f"{ref} {verb} {a} degrees {'clockwise' if c else 'anticlockwise'}." for a, c in turns)
            return f"{text} Which direction is {ref[0].lower() + ref[1:] if who != p else ref} facing now?", COMPASS[h], "direction"
        return render_turn

    two = d >= 3 and r.random() < .5
    walks, ends = [], []
    for _ in range(2 if two else 1):
        h = r.choice((0, 2, 4, 6))
        x = y = 0
        w = []
        for i in range(max(3, d + 3 - 2 * two)):
            t = None
            if i:
                t = r.choice(["left", "right", "left", "right", "around"])
                h = (h + {"left": 6, "right": 2, "around": 4}[t]) % 8
            k = r.randint(2, 15 + d)
            x, y = x + VEC[h][0] * k, y + VEC[h][1] * k
            w.append((t, h, k))
        walks.append(w)
        ends.append((x, y))
    dx, dy = (ends[1][0] - ends[0][0], ends[1][1] - ends[0][1]) if two else ends[0]
    ask = r.choice(["dir", "dist"])
    if ask == "dist":
        q2 = math.isqrt(dx * dx + dy * dy)
        need(q2 and q2 * q2 == dx * dx + dy * dy)
        need(dx and dy or r.random() < .1)                # mostly real right triangles
    else:
        need(dx or dy)

    def render(s):
        p = names(s, 2)
        unit, verb, start = s.choice([("km", "walks", "home"), ("m", "walks", "the school gate"), ("km", "cycles", "the temple"),
                                      ("km", "drives", "the depot"), ("m", "runs", "the bus stop")])
        out = [f"{p[0]} and {p[1]} both start from {start}." if two else f"{p[0]} starts from {start}."]
        for who, w in zip(p, walks):
            for i, (t, h, k) in enumerate(w):
                if t is None:
                    out.append(f"{who} {verb} {k} {unit} towards the {COMPASS[h]}.")
                else:
                    turn = "turns around" if t == "around" else f"turns {t}"
                    out.append(f"{s.choice(['Then', 'Next,'])} {who} {turn} and {verb} {k} {unit}.")
        if ask == "dist":
            q = (f"What is the straight-line distance (in {unit}) between {p[0]} and {p[1]} at the end?" if two else
                 f"What is the straight-line distance (in {unit}) between {p[0]}'s final position and {start}?")
            return " ".join(out) + " " + q, str(q2), "integer"
        q = (f"At the end, in which direction is {p[1]} from {p[0]}?" if two else
             f"In which direction is {p[0]}'s final position from {start}?")
        return " ".join(out) + " " + q, compass_of(dx, dy), "direction"

    return render


# ---- coding-decoding ---------------------------------------------------------------------------------------
WORDS = ("AGRA APPLE ARTIST BASKET BERRY BLACK BOOK BOTTLE BRAVE BRIDGE BUCKET CAMEL CANDLE CARPET CASTLE CHAIR CHESS CITY "
         "CRICKET DANCE DELHI DIWALI DOCTOR DONKEY DOOR EAGLE FARMER FIELD FLUTE FOREST GARDEN GLOVES GOLD GRAPE GRASS "
         "GREEN GUAVA HAMMER HAPPY HONEY HORSE HOUSE JACKET KITE LADDER LAMP LAPTOP LEAF LEMON LETTER LIGHT LOGIC LOTUS "
         "MARKET MELON MIRROR MONKEY MOON MORNING MOUSE MUSIC NIGHT NORTH NUMBER OCEAN ORBIT PALACE PAPER PARROT PEACH "
         "PENCIL PILLOW PLANET PLANT POCKET PUZZLE QUICK RABBIT RICE RIVER ROCKET ROOT SCHOOL SCREEN SHIRT SILVER SINGER "
         "SMART SNAKE SOUTH SPRING STAR STORM SUGAR TABLE TEACHER TRAIN TRUCK TURTLE VILLAGE WALLET WATER WHITE WINDOW "
         "WINTER WORLD ANCHOR BUTTER CIRCLE DESERT ENGINE FINGER GUITAR ISLAND JUNGLE KITTEN MAGNET NEEDLE ORANGE PIRATE "
         "SADDLE TEMPLE VIOLIN WHEEL YELLOW ZEBRA").split()
SHIFTS = ([("const", k, 0) for k in range(-9, 10)] + [("alt", a, b) for a in range(-5, 6) for b in range(-5, 6) if a != b]
          + [("prog", a, b) for a in range(-5, 6) for b in (-2, -1, 1, 2)])


def encode(word, rule):
    rev, swap, opp, (kind, a, b) = rule
    x = [ord(c) - 65 for c in word]
    if rev:
        x = x[::-1]
    if swap:
        for i in range(0, len(x) - 1, 2):
            x[i], x[i + 1] = x[i + 1], x[i]
    if opp:
        x = [25 - v for v in x]
    return "".join(chr((v + (a if kind == "const" or (kind == "alt" and i % 2 == 0) else b if kind == "alt" else a + b * i)) % 26 + 65)
                   for i, v in enumerate(x))


def coding(r, d):
    kind = r.choice(["letters", "letters", "phrases", "number"])
    if kind == "letters":
        ops = [r.random() < .5 for _ in range(3)] if d >= 4 else [False] * 3
        need(d < 4 or 1 <= sum(ops) <= (1 if d <= 5 else 2))
        rule = (*ops, r.choice(SHIFTS))
        need(rule != (False, False, False, ("const", 0, 0)))
        ex = r.sample(WORDS, 2 if d <= 5 else 3)
        target = r.choice([w for w in WORDS if w not in ex])
        codes = [encode(w, rule) for w in ex]
        fits = [q for q in ((a, b, c, sh) for a in (0, 1) for b in (0, 1) for c in (0, 1) for sh in SHIFTS)
                if all(encode(w, q) == c for w, c in zip(ex, codes))]
        decode = r.random() < .4
        code = encode(target, rule)
        need(all(encode(target, q) == code for q in fits))  # every rule that fits the examples gives the same answer

        def render_letters(s):
            intro = s.choice(["In a certain code language, every word is coded by applying the same rule to its letters.",
                              "A spy disguises each word by the same letter rule.",
                              "In a code, words are written in a disguised form, always following the same rule."])
            text = (f"{intro} The rule may reorder letters, replace them, or both. Letters are counted in alphabetical order "
                    f"with wrap-around (after Z comes A, and before A comes Z). "
                    + join(f"{w} is written as {c}" for w, c in zip(ex, codes)) + ". ")
            if decode:
                return text + f"Using the same rule, decode {code}. Give the word in capital letters.", target, "word"
            return text + f"How is {target} written in that code?", code, "sequence"
        return render_letters

    if kind == "phrases":
        nw, ns, size = 5 + d, 3 + d // 2, 3 + d // 3
        stm = [r.sample(range(nw), size) for _ in range(ns)]
        used = sorted({w for x in stm for w in x})
        sig = {w: tuple(w in x for x in stm) for w in used}
        solo = [w for w in used if list(sig.values()).count(sig[w]) == 1]
        need(solo)
        t = r.choice(solo)
        need(d < 4 or sum(sig[t]) < ns)
        back = r.random() < .5
        codeorder = [r.sample(x, len(x)) for x in stm]

        def render_phrases(s):
            w = s.sample("sky blue river deep bird daily cold sings tea flows small early read we green lamp happy runs rain "
                         "road old song bright moon stone quiet market fish".split(), nw)
            syl = [a + b for a in "bdfgklmnprstvz" for b in ("a", "o", "i", "ek", "ul", "an", "it", "or")]
            c = s.sample(syl, nw)
            intro = s.choice(["In a code used by a group of friends", "In a certain code language", "In a secret code"])
            lines = "; ".join(f"({i}) '{' '.join(w[j] for j in x)}' is written as '{' '.join(c[j] for j in y)}'"
                              for i, (x, y) in enumerate(zip(stm, codeorder), 1))
            text = (f"{intro}, {lines}. Each word always has the same code, different words have different codes, and the codes "
                    "in a coded phrase may be in a different order from the words. ")
            return (text + f"What does '{c[t]}' stand for?", w[t], "word") if back else \
                (text + f"What is the code for '{w[t]}'?", c[t], "word")
        return render_phrases

    ex = r.sample(WORDS, 4)
    val = lambda w, rev: sum((26 - (ord(c) - 65)) if rev else ord(c) - 64 for c in w)  # noqa: E731
    num = lambda w, q: q[1] * val(w, q[0]) + q[2] * len(w) + q[3]  # noqa: E731
    rule = (r.random() < .5, r.choice([1, 2, 3] if d >= 4 else [1, 2]), r.choice([-3, -2, -1, 0, 1, 2, 3]), r.randint(-9, 9))
    *given, target = ex
    fits = [q for q in itertools.product((False, True), (1, 2, 3, 4), range(-5, 6), range(-12, 13))
            if all(num(w, q) == num(w, rule) for w in given)]
    need(all(num(target, q) == num(target, rule) for q in fits) and num(target, rule) > 0)

    def render_number(s):
        intro = s.choice(["A number code assigns one number to every word, worked out from the letters of the word.",
                          "In a certain code, each word is replaced by a single number calculated from its letters."])
        return (f"{intro} The calculation uses the alphabet positions of the letters (counted from A or from Z) and may also use "
                f"the number of letters. {join(f'{w} = {num(w, rule)}' for w in given)}. What is the code for {target}?",
                str(num(target, rule)), "integer")
    return render_number


# ---- series ------------------------------------------------------------------------------------------------
def series(r, d):
    def poly(n):
        kind = r.choice(["quad", "cube", "cubic_diff", "square_pm", "nn"])
        a, b, s0 = r.randint(1, 4), r.randint(-5, 9), r.randint(1, 5)
        if kind == "quad":
            return [a * (i + s0) ** 2 + b * (i + s0) for i in range(n)], f"terms are {a}n^2 {b:+}n"
        if kind == "cube":
            return [(i + s0) ** 3 + b for i in range(n)], f"cubes {b:+}"
        if kind == "nn":
            return [(i + s0) ** 3 - r0 * (i + s0) for r0 in [r.choice((1, 2, -1))] for i in range(n)], "n^3 and n"
        x, out = r.randint(1, 30), []
        for i in range(n):
            out.append(x)
            x += (i + s0) ** 2 + b if kind == "square_pm" else a * (i + 1) * (i + 2) + b
        return out, "differences follow a square-type pattern"

    def ops(n):
        kind = r.choice(["axb", "grow", "alt", "alt3"])
        x, m, c = r.randint(1, 9), r.choice((2, 3)), r.randint(-4, 9) or 1
        c2, c3 = r.randint(1, 9), r.randint(1, 9)
        out = []
        for i in range(n):
            out.append(x)
            if kind == "axb":
                x = m * x + c
            elif kind == "grow":
                x = x * (i + 1) + (i + 1)
            elif kind == "alt":
                x = x * m if i % 2 else x + c2
            else:
                x = [x + c2, x * m, x - c3][i % 3]
        return out, "each term comes from the previous one by a fixed cycle of operations"

    def linear(n):
        x, k = r.randint(1, 60), r.choice([i for i in range(-9, 13) if i])
        return [x + k * i for i in range(n)], ""

    def geo(n):
        x, k = r.randint(1, 5), r.choice((2, 3))
        return [x * k ** i for i in range(n)], ""

    def fib(n):
        x, c = [r.randint(1, 9), r.randint(1, 9)], r.randint(0, 4)
        while len(x) < n:
            x.append(x[-1] + x[-2] + c)
        return x, ""

    mixed = False
    if d <= 3:
        seq = r.choice([poly, ops, fib])(8)[0]
    elif r.random() < .45:                                # two interleaved non-trivial series
        a, b = r.choice([poly, fib])(5)[0], r.choice([linear, geo, linear])(5)[0]
        seq, mixed = [v for p in zip(a, b) for v in p][: r.choice((9, 10))], True
    else:
        seq = r.choice([poly, ops, fib])(9)[0]
    need(max(map(abs, seq)) < 60000 and len(set(seq)) > len(seq) - 3)
    style = r.choice(["next", "missing", "wrong"]) if d >= 4 else "next"
    letters = style == "next" and r.random() < .25
    if letters:                                           # letter+number terms
        k, x = r.choice([i for i in range(-7, 8) if i]), r.randrange(26)
        let = [chr((x + k * i) % 26 + 65) for i in range(len(seq))]
        terms = [f"{a}{b}" for a, b in zip(let, seq)]
    else:
        terms = [str(v) for v in seq]
    i = r.randrange(2, len(seq) - 2)
    if style == "wrong":
        need(not mixed)                                   # five terms per strand cannot prove which one is wrong
        good = seq[i]
        bad = good + r.choice((-1, 1)) * r.randint(2, max(3, abs(good) // 12 + 3))
        need(bad not in seq)
        terms[i] = str(bad)
        ans = str(bad)
    elif style == "missing":
        ans, terms[i] = terms[i], "?"
    else:
        ans = terms.pop()

    def render(s):
        t = ", ".join(terms)
        if style == "wrong":
            q = s.choice([f"Exactly one number in the sequence {t} is wrong. Which number is wrong?",
                          f"In the series {t}, exactly one term does not fit the pattern followed by the others. Which number is wrong?"])
        elif style == "missing":
            q = s.choice([f"Find the missing term (?) in the series {t}.", f"One term of the sequence {t} has been replaced by '?'. What is it?"])
        else:
            q = s.choice([f"What comes next in the series {t}, ...?", f"Find the next term of the sequence: {t}, ?",
                          f"A machine prints {t}. What does it print next?"])
            if letters:
                q += " (Letters run in alphabetical order with wrap-around: after Z comes A.)"
        return q, ans, "sequence" if letters else "integer"
    return render


# ---- clocks and calendars ----------------------------------------------------------------------------------
MONTHS = "January February March April May June July August September October November December".split()


def hm(m):
    m %= 1440
    return f"{m // 60:02d}:{m % 60:02d}"


def dur(m):
    h, x = divmod(m, 60)
    parts = [f"{h} hour{'s' * (h != 1)}"] * bool(h) + [f"{x} minute{'s' * (x != 1)}"] * bool(x)
    return " ".join(parts)


def calendar(r, d):
    kind = r.choice(["date", "date", "rel", "drift", "trip", "angle", "hands", "count"])
    if kind == "date":
        a = dt.date(r.randint(1850, 2090), r.randint(1, 12), r.randint(1, 28))
        b = dt.date(min(2399, max(1601, a.year + r.choice((-1, 1)) * r.randint(5 * d, 25 * d))), r.randint(1, 12), r.randint(1, 28))
        f = lambda x: f"{x.day} {MONTHS[x.month - 1]} {x.year}"  # noqa: E731
        return lambda s: (s.choice([f"{f(a)} is a {DAYS[a.weekday()]}. On which day of the week does {f(b)} fall?",
                                    f"An old diary shows that {f(a)} is a {DAYS[a.weekday()]}. What day of the week is {f(b)}?"])
                          + " Use the (proleptic) Gregorian calendar.", DAYS[b.weekday()], "day")
    if kind == "rel":                                     # "day before yesterday was ..." chains
        base, off = r.randrange(7), [r.choice((-3, -2, -1, 1, 2, 3)) for _ in range(1 + d // 4)]
        k = r.randint(20, 60 * d)
        back = r.random() < .5
        shift = sum(off)
        today = (base - shift) % 7

        def phrase(o):
            n = abs(o)
            return f"{NUM[n]} day{'s' * (n > 1)} {'after' if o > 0 else 'before'}"
        ans = DAYS[(today + (-k if back else k)) % 7]
        return lambda s: (f"The day that is {' '.join(phrase(o) for o in off)} today is a {DAYS[base]}. What day of the week "
                          + (f"was it {k} days before today?" if back else f"will it be {k} days after today?"), ans, "day")
    if kind == "drift":                                   # clock gains/loses, over more than a day at higher levels
        rate, gain = r.choice([2, 3, 4, 5, 6, 8, 10, 12]), r.random() < .5
        start, true = 60 * r.randint(5, 12), 60 * r.randint(6, 10 + 5 * d) + r.choice((0, 30))
        shown = F(true * (60 + (rate if gain else -rate)), 60)
        need(shown.denominator == 1)
        if d >= 5 and r.random() < .5:                    # inverse: read the faulty clock, find the true time
            need(shown < 60 * 23)
            return lambda s: (f"{s.choice(['A wall clock', 'An old tower clock', 'A watch'])} is set to the correct time at {hm(start)}. "
                              f"It {'gains' if gain else 'loses'} {rate} minutes every hour (of correct time). What is the correct "
                              f"time when the clock first shows {hm(start + int(shown))}{' the next day' if start + shown >= 1440 else ''}?",
                              hm(start + true), "time")
        days = (start + true) // 1440
        when = ["the same day", "the next day"][days] if days < 2 else f"{days} days later"
        return lambda s: (f"{s.choice(['A wall clock', 'An old tower clock', 'A watch'])} is set to the correct time at {hm(start)}. "
                          f"It {'gains' if gain else 'loses'} {rate} minutes every hour (of correct time). What time does it show "
                          f"when the correct time is {hm(start + true)} {when}?", hm(start + int(shown)), "time")
    if kind == "trip":
        legs = [(r.randint(3, 40) * 5, r.randint(1, 18) * 5) for _ in range(min(5, 1 + (d + 1) // 2))]
        total, start = sum(a + b for a, b in legs) - legs[-1][1], r.randrange(0, 288) * 5
        zone = r.choice((-210, -150, -90, 90, 150, 210, 330)) if d >= 5 else 0
        back = r.random() < .4

        def render_trip(s):
            p = names(s, 1)[0]
            v = s.choice(["train", "bus", "flight", "ferry"])
            t = []
            for i, (a, b) in enumerate(legs):
                t.append(f"{v} {i + 1} takes {dur(a)}")
                if i < len(legs) - 1:
                    t.append(f"then there is a wait of {dur(b)}")
            z = (f" Clocks at the destination are {dur(abs(zone))} {'ahead of' if zone > 0 else 'behind'} those at the start; "
                 "every clock time given is the local time of that place.") if zone else ""
            body = "; ".join(t)
            if back:
                return (f"{p} reaches the destination at {hm(start + total + zone)}. On the journey, {body}.{z} At what time did "
                        f"{p} leave?", hm(start), "time")
            return (f"{p} leaves at {hm(start)}. On the journey, {body}.{z} At what time does {p} reach the destination?",
                    hm(start + total + zone), "time")
        return render_trip
    if kind == "angle":
        h, m, sec = r.randint(1, 12), r.randrange(60), r.choice((0, 20, 40)) if d >= 5 else 0
        x = abs(F(30 * (h % 12)) + F(m, 2) + F(sec, 120) - 6 * (m + F(sec, 60))) % 360
        x = min(x, 360 - x)
        big = r.random() < .5
        ans = dec(360 - x if big else x)
        t = f"{h}:{m:02d}" + (f":{sec:02d}" if sec else "")
        return lambda s: (s.choice([f"What is the {{}} angle (in degrees) between the hour hand and the minute hand of a clock at {t}?",
                                    f"An analogue clock shows {t}. Find the {{}} angle, in degrees, formed by its hour and minute hands."]
                                   ).format("larger (reflex)" if big else "smaller"), ans, "decimal")
    if kind == "hands":                                   # how often the hands make an angle; counted exactly
        h1 = r.randint(0, 11)
        span = r.randint(2, 6 + d)
        ang = r.choice([0, 90, 180, 60, 120])
        cnt = sum(1 for k in range(-40, 400) for a in {ang, 360 - ang if ang % 180 else ang}
                  if h1 * 60 < F(2 * (360 * k + a), 11) < (h1 + span) * 60)
        what = {0: "exactly on top of each other", 180: "pointing in exactly opposite directions", 90: "at right angles"}.get(
            ang, f"exactly {ang} degrees apart")
        on = [t for t in (h1 * 60, (h1 + span) * 60) if (F(11 * t, 2) % 360) in (ang, (360 - ang) % 360)]
        need(not on)                                      # no doubt about the end points
        return lambda s: (f"How many times are the hour hand and the minute hand of a clock {what} between {hm(h1 * 60)} and "
                          f"{hm((h1 + span) * 60)}{' the next day' if h1 + span >= 24 else ''}? "
                          "Assume both hands move continuously.", str(cnt), "integer")
    y, day = r.randint(1901, 2080), r.randrange(7)
    m1 = r.randint(1, 12)
    a, b = dt.date(y, m1, 1), dt.date(y + (m1 + d > 12), (m1 + d - 1) % 12 + 1, 1) - dt.timedelta(1)
    cnt = sum((a + dt.timedelta(i)).weekday() == day for i in range((b - a).days + 1))
    span = f"from 1 {MONTHS[a.month - 1]} {a.year} to {b.day} {MONTHS[b.month - 1]} {b.year}, both days included"
    return lambda s: (f"1 {MONTHS[a.month - 1]} {a.year} is a {DAYS[a.weekday()]}. How many {DAYS[day]}s are there {span}?", str(cnt), "integer")


# ---- arithmetic --------------------------------------------------------------------------------------------
def arith(r, d):
    kind = r.choice(["split", "split", "nrr", "chase", "work", "ages", "average", "interest", "mixture", "speed", "profit"])
    if kind == "split":
        n, m = min(6, 3 + d // 2), 2 + d // 2 + r.randint(0, 1)
        net, bills = [0] * n, []
        for _ in range(m):
            sh = sorted(r.sample(range(n), r.randint(2, n)))
            pay, amt = r.randrange(n), len(sh) * r.randint(5, 95) * 10
            bills.append((pay, amt, sh))
            net[pay] += amt
            for i in sh:
                net[i] -= amt // len(sh)
        trans = []
        if d >= 4:
            for _ in range(d // 4):
                a, b = r.sample(range(n), 2)
                x = r.randint(5, 60) * 10
                trans.append((a, b, x))
                net[a] += x
                net[b] -= x
        t = r.randrange(n)
        ask = r.choice(["net", "max", "min"])
        need(net[t] and len(set(net)) == n)

        def render_split(s):
            p = names(s, n)
            place = s.choice(["Udaipur", "Hampi", "Munnar", "Goa", "Shimla", "Coorg"])
            things = s.sample(["hotel rooms", "petrol", "dinner", "train tickets", "museum tickets", "a boat ride", "groceries",
                               "breakfast", "a taxi", "movie tickets"], m)
            t_ = [s.choice([f"{join(p)} went on a trip to {place}.", f"Friends {join(p)} shared expenses on a weekend trip to {place}.",
                            f"Flatmates {join(p)} keep a common account."])]
            for (a, x, sh), th in zip(bills, things):
                w = "all of them" if len(sh) == n else join(p[i] for i in sh)
                t_.append(f"{p[a]} paid ₹{x:,} for {th}, to be split equally among {w}.")
            for a, b, x in trans:
                t_.append(f"Later {p[a]} sent ₹{x:,} to {p[b]} by UPI.")
            t_ = " ".join(t_) + " After all bills are split as described and any transfers are counted, "
            if ask == "net":
                return (t_ + f"what is {p[t]}'s net balance in rupees? Give a positive number if {p[t]} should receive money and "
                        f"a negative number if {p[t]} should pay.", str(net[t]), "integer")
            i = net.index(max(net) if ask == "max" else min(net))
            return t_ + ("who should receive the largest amount?" if ask == "max" else "who has to pay the largest amount?"), p[i], "name"
        return render_split
    teams = "Pune Panthers|Jaipur Jaguars|Lucknow Lions|Indore Invincibles|Kolkata Comets|Hyderabad Hawks|Nagpur Knights|Surat Strikers"
    OV = "(An over has 6 balls; x.y overs means x complete overs and y extra balls.)"
    ov = lambda b: f"{b // 6}" + (f".{b % 6}" if b % 6 else "")  # noqa: E731
    EX = " Give the exact value."
    if kind == "nrr":
        k = min(4, 1 + d // 2)
        g = [(r.randint(110, 210), r.choice([120, 120, r.randint(90, 119)]), r.randint(110, 210), r.choice([120, 120, r.randint(90, 119)]))
             for _ in range(k)]
        A, B, C, D = map(sum, zip(*g))
        ans = dec(F(6 * A, B) - F(6 * C, D))

        def render_nrr(s):
            t = s.sample(teams.split("|"), k + 1)
            rows = "\n".join(f"- vs {o}: scored {a} in {ov(b)} overs, conceded {c} in {ov(e)} overs." for o, (a, b, c, e) in zip(t[1:], g))
            return (f"In a T20 league, the {t[0]} have played {k} matches:\n{rows}\nFor this question, net run rate = (total runs scored / "
                    "total overs faced) - (total runs conceded / total overs bowled), with totals taken over all matches and actual overs "
                    f"used in every match. {OV} What is the {t[0]}' net run rate?{EX}", ans, "decimal")
        return render_nrr
    if kind == "chase":
        phases = [(r.choice((4, 5, 6, 8, 10)), F(r.randint(40, 110), 10)) for _ in range(1 + d // 3)]
        done, runs = sum(o for o, _ in phases), sum(o * q for o, q in phases)
        first = r.randint(140, 230)
        need(done < 18 and runs.denominator == 1 and runs < first)
        ans = dec(F(first + 1 - runs) / (20 - done))
        return lambda s: (lambda t: (f"In a 20-over match the {t[0]} scored {first} runs. In reply, the {t[1]} scored at "
                                     + join(f"{dec(q)} runs per over {'for the first' if i == 0 else 'for the next'} {o} overs"
                                            for i, (o, q) in enumerate(phases))
                                     + f". To win, the {t[1]} must score one run more than the {t[0]}' total. What run rate (runs per over) do "
                                     f"they need over the remaining overs to win off the last ball?{EX}", ans, "decimal"))(s.sample(teams.split("|"), 2))
    if kind == "work":
        k = 2 if d <= 4 else 3
        t = r.sample(range(6, 41), k)
        leave = [r.randint(1, 8) for _ in range(k - 1)]
        done, day, rem = F(0), 0, list(range(k))
        for i, x in enumerate(leave):
            done += x * sum(F(1, t[j]) for j in rem)
            rem.remove(i)
            day += x
        need(done < 1)
        ans = dec(day + (1 - done) * t[-1])

        def render_work(s):
            p, job = names(s, k), s.choice(["paint a hall", "tile a floor", "build a wall", "harvest a field", "type a report"])
            txt = join(f"{a} can {job} alone in {x} days" for a, x in zip(p, t)) + ". They all start together. "
            txt += " ".join(f"{p[i]} leaves {'after' if i == 0 else 'after a further'} {x} day{'s' * (x > 1)}." for i, x in enumerate(leave))
            return f"{txt} {p[-1]} finishes the remaining work alone. How many days does the whole job take in total?{EX}", ans, "decimal"
        return render_work
    if kind == "ages":
        x = r.sample(range(8, 70), 3)
        k1, k2 = r.randint(2, 8), r.randint(2, 12)
        need(min(x) > k1)
        g = math.gcd(x[0], x[1])
        a, b = x[0] // g, x[1] // g
        p1, p2 = x[0] + k2, x[1] + k2
        g2 = math.gcd(p1, p2)
        need(a != b and max(a, b, p1 // g2, p2 // g2) < 30 and a * (p2 // g2) != b * (p1 // g2))
        tot = sum(x) - 3 * k1
        return lambda s: (lambda p: (f"The ratio of the present ages of {p[0]} and {p[1]} is {a} : {b}. {k2} years from now, the ratio will "
                                     f"be {p1 // g2} : {p2 // g2}. {k1} years ago, the sum of the ages of {join(p)} was {tot} years. (All ages "
                                     f"are whole numbers of years.) What is {p[2]}'s present age?", str(x[2]), "integer"))(names(s, 3))
    if kind == "average":
        n, avg = r.randint(8, 40), r.randint(20, 70)
        wrong, right = r.sample(range(10, 99), 2)
        join_ = r.randint(1, 4)
        new = r.randint(20, 90)
        ans = dec(F(n * avg - wrong + right + join_ * new, n + join_))
        return lambda s: (f"The average {s.choice(['marks', 'weight in kg', 'score'])} of {n} {s.choice(['students', 'players', 'trainees'])} was "
                          f"found to be {avg}. Later it was noticed that one value, {right}, had been wrongly read as {wrong}. After correcting it, "
                          f"{join_} more {'people' if join_ > 1 else 'person'} with an average of {new} joined the group. What is the average of the "
                          f"whole group now?{EX}", ans, "decimal")
    if kind == "interest":
        P, q, t = r.randint(2, 60) * 500, r.choice([4, 5, 8, 10, 12, 15, 20]), r.choice((2, 3))
        ci = P * (1 + F(q, 100)) ** t - P
        si = F(P * q * t, 100)
        ask = r.choice(["diff", "ci"])
        ans = dec(ci - si if ask == "diff" else ci)
        return lambda s: (f"{s.choice(['A sum of', 'A loan of', 'A deposit of'])} ₹{P:,} is kept for {t} years at {q}% per annum. "
                          + (f"By how many rupees does the compound interest (compounded yearly) exceed the simple interest?" if ask == "diff"
                             else "What is the compound interest in rupees, compounded yearly?") + EX, ans, "decimal")
    if kind == "mixture":
        v, p = r.randint(4, 30) * 5, r.randint(1, 19) * 5
        take, k = r.choice([5, 10, 15, 20, 25]), 1 + (d >= 5) + (d >= 7)
        need(take < v)
        left = F(v * p, 100) * (1 - F(take, v)) ** k
        ans = dec(left)
        return lambda s: (lambda a: (f"A vessel holds {v} litres of a mixture that is {p}% {a} and the rest water. {take} litres of the mixture are drawn "
                                     f"out and replaced with water" + (f", and this is done {NUM[k]} times in all" if k > 1 else "")
                                     + f". How many litres of {a} are left in the vessel?{EX}", ans, "decimal"))(s.choice(["milk", "juice", "acid", "syrup"]))
    if kind == "speed":
        a, b = r.sample(range(30, 121, 5), 2)
        l1, l2 = r.randint(8, 40) * 10, r.randint(8, 40) * 10
        same = r.random() < .5
        need(a > b)
        ans = dec(F(l1 + l2) / (F(a - b if same else a + b) * F(5, 18)))
        return lambda s: (f"Two trains, {l1} m and {l2} m long, run on parallel tracks at {a} km/h and {b} km/h in "
                          f"{'the same direction' if same else 'opposite directions'}. How many seconds does the faster train take to "
                          f"pass the slower one completely?{EX}", ans, "decimal")
    c, up, off = r.randint(2, 60) * 50, r.choice([20, 25, 30, 40, 50, 60]), r.choice([5, 10, 15, 20, 25])
    off2 = r.choice([5, 10, 20]) if d >= 5 else 0
    sp = F(c) * (100 + up) / 100 * (100 - off) / 100 * (100 - off2) / 100
    need(sp != c)
    ans = dec((sp - c) * 100 / c)
    return lambda s: (f"A shopkeeper buys {s.choice(['a fan', 'a chair', 'a jacket', 'a mixer'])} for ₹{c:,}, marks it {up}% above cost and sells it at a "
                      f"discount of {off}%" + (f" followed by a further discount of {off2}% on the reduced price" if off2 else "")
                      + f". What is the profit as a percentage of the cost? Give a negative number for a loss.{EX}", ans, "decimal")


PUBLIC = {f.__name__: f for f in (seating, blood, scheduling, direction, coding, series, calendar, arith)}
__all__ = ["PUBLIC", "Family", "Retry"]
