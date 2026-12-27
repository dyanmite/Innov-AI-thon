"""Turn attempts into fine-tuning data by the pass rate of each skeleton over its skins.

all attempts right  -> already mastered, dropped
some right          -> the shortest right solution of each skin, in the student's own words (only the answer line is tidied)
none right          -> a right solution by the teacher model, else the official solution (public puzzles only)

python pick.py --student runs/student*.jsonl [--teacher runs/teacher*.jsonl] --kit KIT --out runs/sft.jsonl --need runs/need.txt
--mode gold | oneskin | noselect gives the training sets of the ablations.
"""
import argparse
import collections
import json
import random
import re
import sys

from solve import ANSWER_RE, NESTED_RE, extract_answer   # ours, imported before the kit (which has its own solve.py) joins the path

MAX_TOKENS = 700                  # leaves room under the 1,024-token limit for harder puzzles
MIN_PASS = {"syllogism": 4, "knights": 3, "culprit": 3, "dice": 3}    # few possible answers: guard against lucky guesses
CAP = 0.07                        # no puzzle type may exceed this share, so the 8 public families stay below half

ap = argparse.ArgumentParser()
ap.add_argument("--puzzles", default="data/train_puzzles.jsonl")
ap.add_argument("--student", nargs="+", required=True)
ap.add_argument("--teacher", nargs="*", default=[])
ap.add_argument("--kit", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--need", help="write the ids of puzzles whose skeleton the student never solved")
ap.add_argument("--mode", choices=["full", "gold", "oneskin", "noselect"], default="full")
ap.add_argument("--n", type=int, help="use exactly this many examples (equal-size ablations)")


def right(p, s, score):
    return score.normalize_answer(extract_answer(s["text"]), p["answer_type"]) == score.normalize_answer(p["answer"], p["answer_type"])


def clean(t):
    """End the text with one plain 'ANSWER: x' line: drops bold marks around it and a 'Final Answer' heading above it."""
    *body, last = t.strip().splitlines() or [""]
    m = NESTED_RE.fullmatch(last)
    if not m:
        return ""
    while body and re.fullmatch(r"[*_`#\s-]*((the\s+)?(final\s+)?answer)?[*_`\s:-]*", body[-1], re.I):
        body.pop()
    return "\n".join(body) + "\n\nANSWER: " + m[1].strip(" *_`")


def usable(p, s, score):
    """The tidied text if it is right, finished, short enough and has a single ANSWER line after some reasoning, else ''."""
    t = clean(s["text"])
    ok = (s["stop"] and s["n_tokens"] <= MAX_TOKENS and len(ANSWER_RE.findall(t)) == 1 and "<think>" not in t
          and t.rfind("ANSWER:") >= 60 and "*" not in t.splitlines()[-1] and right(p, {"text": t}, score))
    return t if ok else ""


def capped(rows, share):
    """Limit every family to `share` of the final set; the limit is relative to what remains."""
    fams = collections.defaultdict(list)
    for r in rows:
        fams[r["family"]].append(r)
    lim = max(map(len, fams.values()))
    while lim > 1 and lim > max(share, 1.2 / len(fams)) * sum(min(len(v), lim) for v in fams.values()):
        lim -= 1
    return [r for v in fams.values() for r in v[:lim]]


def main():
    a = ap.parse_args()
    sys.path.insert(0, a.kit)
    import evaluate as score
    load = lambda files: {r["id"]: r["samples"] for f in files for r in map(json.loads, open(f, encoding="utf-8"))}  # noqa: E731
    puz = [json.loads(x) for x in open(a.puzzles, encoding="utf-8")]
    student, teacher = load(a.student), load(a.teacher)
    taught = {p["family"] for p in puz if p.get("solution")}     # these have worked solutions, no teacher needed
    groups = collections.defaultdict(list)
    for p in puz:
        if p["id"] in student:
            groups[p["sid"]].append(p)
    rows, need, stat, per, gap = [], [], collections.Counter(), collections.defaultdict(lambda: [0, 0]), []
    rng = random.Random(0)
    for sid in sorted(groups):
        ps = sorted(groups[sid], key=lambda p: p["skin"])
        rate = [[right(p, s, score) for s in student[p["id"]]] for p in ps]
        ok, tot = sum(map(sum, rate)), sum(map(len, rate))
        fam = ps[0]["family"]
        per[fam][0] += ok
        per[fam][1] += tot
        if len(ps) == 2:
            gap.append(abs(sum(rate[0]) / len(rate[0]) - sum(rate[1]) / len(rate[1])))
        if a.mode == "gold":
            if ps[0].get("solution"):
                rows.append({**ps[0], "response": ps[0]["solution"], "source": "official"})
            continue
        if a.mode == "oneskin":
            ps = ps[:1]
        if ok == tot and a.mode != "noselect":
            stat["mastered"] += 1
            continue
        found = []
        if ok >= MIN_PASS.get(fam, 1):
            for p in ps:
                good = [s for s in student[p["id"]] if usable(p, s, score)]
                if good:
                    s = rng.choice(good) if a.mode == "noselect" else min(good, key=lambda s: s["n_tokens"])
                    found.append({**p, "response": usable(p, s, score), "source": "student"})
        if ok == 0:
            need += [p["id"] for p in ps if fam not in taught]
            for p in ps:
                good = [s for s in teacher.get(p["id"], []) if usable(p, s, score)]
                if good:
                    found.append({**p, "response": usable(p, min(good, key=lambda s: s["n_tokens"]), score), "source": "teacher"})
                elif p.get("solution"):
                    found.append({**p, "response": p["solution"].strip(), "source": "official"})
        stat[found[0]["source"] if found else "unsolved" if ok == 0 else "no clean solution"] += 1
        rows += found
    rng.shuffle(rows)
    if a.mode != "gold":
        rows = capped(rows, CAP)
        rng.shuffle(rows)
    if a.n:
        assert len(rows) >= a.n, f"only {len(rows)} examples"
        rows = rows[:a.n]
    with open(a.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({k: r[k] for k in ("id", "family", "question", "response", "source")}, ensure_ascii=False) + "\n")
    if a.need:
        open(a.need, "w", encoding="utf-8").write("\n".join(need))
    print("skeletons:", dict(stat), "| examples:", len(rows), dict(collections.Counter(r["source"] for r in rows)))
    if gap:
        print(f"skin gap: {sum(g >= .5 for g in gap) / len(gap):.1%} of skeletons are solved in one wording but mostly failed in the other")
    print("pass rate:", {f: round(x / t, 2) for f, (x, t) in sorted(per.items())})


if __name__ == "__main__":
    main()
