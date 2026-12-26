"""Write data/train_puzzles.jsonl, data/gate.jsonl and data/audit.jsonl. Deterministic: same code, same files.

python build_data.py --kit ../small_brain_big_reasoning_starter_kit

One row per rendered puzzle: id, sid (skeleton id, shared by its skins), skin, family, difficulty, answer_type,
question, answer, tries (how often the student attempts it: 4 + 4 for two skins, 8 for one) and split.
"""
import argparse
import hashlib
import json
import os
import random
from concurrent.futures import ProcessPoolExecutor

from gen_core import HINT, Retry
from gen_other import AUDIT, GATE, RG_AUDIT, RG_GATE, RG_TRAIN, TRAIN, rg_items
from gen_public import PUBLIC

GENS = {**PUBLIC, **TRAIN, **GATE, **AUDIT}


def make(job):
    """One puzzle type: (split tag, type, difficulties, number of skeletons, skins per skeleton) -> rows."""
    tag, fam, levels, n, skins = job
    rows, seen = [], set()
    if fam not in GENS:                                   # Reasoning Gym: one wording only
        seed = int(hashlib.sha256(f"{tag}/{fam}".encode()).hexdigest()[:7], 16)
        for q, a, at in rg_items(fam, 10 * n, seed):
            if q not in seen and len(rows) < n:
                seen.add(q)
                rows.append(row(tag, fam, len(rows), 0, 0, at, q, a, 8))
        return rows
    r, i, attempt = random.Random(f"{tag}/{fam}"), 0, 0
    while i < n:
        attempt += 1                                      # part of the skin seed: a clash must not repeat itself
        d = levels[i % len(levels)]
        try:
            render = GENS[fam](r, d)
        except Retry:
            continue
        out = [render(random.Random(f"{tag}/{fam}/{attempt}/{k}")) for k in range(skins)]
        if any(q in seen for q, _, _ in out) or len({q for q, _, _ in out}) < skins:
            continue
        seen.update(q for q, _, _ in out)
        rows += [row(tag, fam, i, k, d, at, q, a, 8 // skins) for k, (q, a, at) in enumerate(out)]
        i += 1
    return rows


def row(tag, fam, i, skin, d, at, q, a, tries):
    sid = f"{tag}-{fam}-{i:04d}"
    if HINT[at] not in q:
        q = f"{q}{chr(10) if chr(10) in q else ' '}{HINT[at]}"
    return {"id": f"{sid}-{skin}", "sid": sid, "skin": skin, "family": fam, "difficulty": d, "answer_type": at, "question": q,
            "answer": a, "tries": tries, "split": tag}


def dump(path, rows):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for x in rows:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    fams = {x["family"] for x in rows}
    print(f"{path}: {len(rows)} rows, {len({x['sid'] for x in rows})} skeletons, {len(fams)} types, "
          f"sha256 {hashlib.sha256(open(path, 'rb').read()).hexdigest()[:16]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kit", required=True)
    ap.add_argument("--out", default="data")
    ap.add_argument("--scale", type=float, default=1.0, help="fraction of the training set (smoke tests)")
    a = ap.parse_args()
    k = lambda n: max(2, round(n * a.scale))  # noqa: E731
    os.makedirs(a.out, exist_ok=True)

    jobs = [("train", f, (4, 5, 6), k(150), 2) for f in PUBLIC] + [("train", f, (1, 2, 3, 4, 5), k(240), 2) for f in TRAIN]
    jobs += [("train", f, (0,), k(120), 1) for f in RG_TRAIN]
    jobs += [("harder", f, (5, 7), 50, 1) for f in PUBLIC]
    jobs += [("unseen", f, (1, 2, 3, 4), 40, 1) for f in (*GATE, *RG_GATE)]
    jobs += [("audit", f, (1, 2, 3, 4), 50, 1) for f in (*AUDIT, *RG_AUDIT)]
    with ProcessPoolExecutor(min(6, os.cpu_count())) as ex:
        own = {j: ex.submit(make, j) for j in jobs if j[1] in GENS}
        gym = {j: make(j) for j in jobs if j[1] not in GENS}   # in this process: Reasoning Gym is slow to import
        rows = [x for j in jobs for x in (own[j].result() if j in own else gym[j])]

    def official(name, per_family, tag):                  # public families, difficulty 1-3, taken from the kit
        pool = {}
        for line in open(os.path.join(a.kit, "data", name), encoding="utf-8"):
            p = json.loads(line)
            pool.setdefault(p["family"], []).append(p)
        for fam in sorted(pool):
            for p in random.Random(f"{tag}/{fam}").sample(pool[fam], per_family):
                yield {**p, "sid": p["id"], "skin": 0, "tries": 8, "split": tag}

    train = [x for x in rows if x["split"] == "train"] + list(official("train.jsonl", k(200), "train"))
    gate = list(official("dev.jsonl", 50, "seen")) + [x for x in rows if x["split"] in ("harder", "unseen")]
    audit = [x for x in rows if x["split"] == "audit"]
    clash = {x["question"] for x in train} & {x["question"] for x in gate + audit}
    train = [x for x in train if x["question"] not in clash]
    assert not {x["family"] for x in train} & {x["family"] for x in gate + audit if x["split"] in ("unseen", "audit")}
    for part in (train, gate, audit):
        assert len({x["id"] for x in part}) == len(part)
    dump(f"{a.out}/train_puzzles.jsonl", train)
    dump(f"{a.out}/gate.jsonl", gate)
    dump(f"{a.out}/audit.jsonl", audit)
    print(f"removed {len(clash)} training puzzles that also occur in the gate/audit sets")


if __name__ == "__main__":
    main()
