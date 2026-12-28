"""Demo: runs the real solve.py on two puzzles of types the model never trained on, offline, then shows its answers.

python demo.py [weights dir]
"""
import json
import os
import subprocess
import sys

from solve import extract_answer

IDS = ("unseen-balance-0036-0", "unseen-machine-0008-0")
weights = sys.argv[1] if len(sys.argv) > 1 else "weights"
rows = {r["id"]: r for r in map(json.loads, open("data/gate.jsonl", encoding="utf-8")) if r["id"] in IDS}
os.makedirs("runs/demo", exist_ok=True)
with open("runs/demo/in.jsonl", "w", encoding="utf-8") as f:
    f.writelines(json.dumps({"id": i, "question": rows[i]["question"]}) + "\n" for i in IDS)      # no answers in the input
subprocess.run([sys.executable, "solve.py", "--input", "runs/demo/in.jsonl", "--output-dir", "runs/demo/out", "--weights-dir", weights],
               check=True, env={**os.environ, "HF_HUB_OFFLINE": "1", "PYTHONUTF8": "1", "PYTHONWARNINGS": "ignore"})
gens = {}
for g in map(json.loads, open("runs/demo/out/generations.jsonl", encoding="utf-8")):
    gens.setdefault(g["id"], []).append(g["text"])
sys.stdout.reconfigure(encoding="utf-8")
for i in IDS:
    print("\n" + "=" * 100 + f"\nPUZZLE\n{rows[i]['question']}\n\nMODEL\n{gens[i][0].strip()}\n")
    print("Votes:", [extract_answer(t) for t in gens[i]], "| Correct answer:", rows[i]["answer"])
