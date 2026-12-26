"""Shared pieces of the puzzle generators: names, answer hints and a small constraint solver.

A generator is `g(r, d) -> render`: `r` (random.Random) fixes the logical SKELETON at difficulty `d`;
`render(s)` writes it as one SKIN using the skin's own random source `s` and returns
(question_without_hint, answer, answer_type). Rendering the same skeleton twice gives two stories, same logic.
A generator raises Retry when a draw is unusable (ambiguous, trivial, not exactly representable).
"""
from __future__ import annotations

HINT = {  # identical to ANSWER_FORMAT_HINT in the official evaluate.py
    "name": "Answer with just the name.",
    "integer": "Answer with just the integer.",
    "decimal": "Answer with just the number, rounded to 2 decimal places if needed.",
    "day": "Answer with just the day of the week.",
    "direction": "Answer with just the direction (e.g. North, South-West).",
    "word": "Answer with just the word.",
    "sequence": "Answer with just the term, no spaces.",
    "time": "Answer in 24-hour HH:MM format.",
}
MALE = ("Aarav Aditya Arjun Dev Farhan Gaurav Harsh Imran Ishaan Kabir Karthik Manav Nikhil Omkar Pranav Rahul Ravi "
        "Rohan Siddharth Suresh Tarun Varun Vikram Yash Aman Bharat Chetan Deepak Eshan Faisal Girish Hemant Jatin "
        "Kunal Lokesh Mohit Naveen Rajat Sameer Uday Vivek Zubin Daniel Peter Thomas Victor George Oscar").split()
FEMALE = ("Aditi Ananya Asha Bhavna Divya Diya Fatima Gauri Harini Isha Kavya Lakshmi Leela Meera Neha Nisha Pooja "
          "Priya Riya Shreya Sneha Swati Tanvi Zoya Anjali Bina Charu Deepa Ekta Falguni Geeta Hema Indu Jaya Komal "
          "Lata Madhu Nandini Pallavi Rekha Sunita Trisha Uma Vidya Alice Clara Emma Grace Julia").split()
DAYS = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()
NUM = "zero one two three four five six seven eight nine ten eleven twelve".split()
ORD = "zeroth first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth".split()


class Retry(Exception):
    """This random draw does not give a usable puzzle."""


def need(ok):
    if not ok:
        raise Retry


def names(s, n):
    return s.sample(MALE + FEMALE, n)


def join(xs):
    xs = list(xs)
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


def nth(n):
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def numbered(s, clues):
    clues = list(clues)
    s.shuffle(clues)
    return "\n".join(f"{i}. {c}" for i, c in enumerate(clues, 1))


def dec(x):
    """Exact Fraction -> string with at most 2 decimals; Retry if that would need rounding."""
    need((x * 100).denominator == 1)
    v = int(x * 100)
    sign, v = "-" if v < 0 else "", abs(v)
    return sign + f"{v // 100}.{v % 100:02d}".rstrip("0").rstrip(".")


# ---- constraint solver -------------------------------------------------------------------------------------
def solutions(domains, groups, clues, limit):
    """Up to `limit` assignments var->value. groups: all-different var lists. clues: (scope, predicate)."""
    peers = {v: set() for v in domains}
    for g in groups:
        for v in g:
            peers[v] |= set(g) - {v}
    by_var = {v: [c for c in clues if v in c[0]] for v in domains}
    out = []

    def assign(dom, done, v, x):
        dom, done = dict(dom), done | {v}
        dom[v] = (x,)
        for p in peers[v] - done:
            if x in dom[p]:
                dom[p] = tuple(y for y in dom[p] if y != x)
                if not dom[p]:
                    return None
        for scope, fn in by_var[v]:
            free = [u for u in scope if u not in done]
            if not free:
                if not fn(*(dom[u][0] for u in scope)):
                    return None
            elif len(free) == 1:
                f = free[0]
                dom[f] = tuple(y for y in dom[f] if fn(*(y if u == f else dom[u][0] for u in scope)))
                if not dom[f]:
                    return None
        return dom, done

    def rec(dom, done):
        if len(done) == len(dom):
            out.append({v: x[0] for v, x in dom.items()})
            return len(out) >= limit
        v = min((u for u in dom if u not in done), key=lambda u: len(dom[u]))
        for x in dom[v]:
            nxt = assign(dom, done, v, x)
            if nxt and rec(*nxt):
                return True
        return False

    start = {}
    for v, dv in domains.items():
        start[v] = tuple(x for x in dv if all(fn(x) for sc, fn in clues if tuple(sc) == (v,)))
        if not start[v]:
            return []
    rec(start, frozenset())
    return out


def unique_clues(domains, groups, truth, pool):
    """Minimal subset of `pool` [(scope, predicate, data)] with `truth` as its only solution. Earlier = preferred."""
    assert all(fn(*(truth[v] for v in sc)) for sc, fn, _ in pool), "a clue contradicts the hidden arrangement"
    chosen = []

    def other(cl):
        return next((x for x in solutions(domains, groups, [c[:2] for c in cl], 2) if x != truth), None)

    while (alt := other(chosen)) is not None:
        extra = next((c for c in pool if not c[1](*(alt[v] for v in c[0]))), None)
        need(extra is not None)
        chosen.append(extra)
    for c in list(chosen):  # drop clues that turned out to be redundant
        rest = [x for x in chosen if x is not c]
        if other(rest) is None:
            chosen = rest
    return chosen
