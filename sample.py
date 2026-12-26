"""Let a model attempt puzzles several times; one output row per puzzle with all its attempts.

python sample.py --model DIR --input data/train_puzzles.jsonl --out runs/student.jsonl [--shard 0/2] [--tries 4] [--ids need.txt]
Finished chunks are kept, so a restarted session continues where it stopped.
"""
import argparse
import json
import os

from solve import load_engine, make_prompt, read_jsonl

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--input", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--shard", default="0/1")
ap.add_argument("--tries", type=int, help="override the per-puzzle number of attempts")
ap.add_argument("--ids", help="file with the puzzle ids to attempt")
ap.add_argument("--chunk", type=int, default=400)


def main():
    from transformers import AutoTokenizer
    a = ap.parse_args()
    i, n = map(int, a.shard.split("/"))
    rows = read_jsonl(a.input)
    if a.ids:
        keep = set(open(a.ids, encoding="utf-8").read().split())
        rows = [r for r in rows if r["id"] in keep]
    rows = rows[i::n]
    done = set()
    if os.path.exists(a.out):
        good = []
        for line in open(a.out, encoding="utf-8"):
            try:
                good.append(json.loads(line))
            except json.JSONDecodeError:                  # a line cut off when the last session died
                break
        with open(a.out, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(g, ensure_ascii=False) + "\n" for g in good)
        done = {g["id"] for g in good}
    rows = [r for r in rows if r["id"] not in done]
    print(f"{len(done)} done, {len(rows)} to go", flush=True)
    if not rows:
        return
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    tok, engine = AutoTokenizer.from_pretrained(a.model), load_engine(a.model)
    for c in range(0, len(rows), a.chunk):
        part = rows[c:c + a.chunk]
        for tries in sorted({a.tries or r["tries"] for r in part}):
            group = [r for r in part if (a.tries or r["tries"]) == tries]
            outs = engine.run([make_prompt(tok, r["question"]) for r in group], n=tries, greedy=False, seed=1000 + c)
            with open(a.out, "a", encoding="utf-8") as f:
                for r, o in zip(group, outs):
                    f.write(json.dumps({"id": r["id"], "samples": [{"text": t, "n_tokens": k, "stop": s} for t, k, s in o]},
                                       ensure_ascii=False) + "\n")
        print(f"{min(c + a.chunk, len(rows))}/{len(rows)}", flush=True)


if __name__ == "__main__":
    main()
