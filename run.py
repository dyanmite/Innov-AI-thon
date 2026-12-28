"""The whole pipeline on Kaggle (T4 x2). Every finished step is skipped when the script is started again.

python run.py baseline   untrained model on the gate, with and without thinking; also measures the speed      (~1 h, estimate)
python run.py sample     student attempts and teacher rescue only; any GPU will do, the results are published as data
python run.py full       pick -> train -> merge at 3 strengths -> gate -> final weights                             (2.7 h, measured)
python run.py ablate     after full: official solutions / one skin / no selection at equal sizes, the untrained model with voting,
                         and two stronger trainings (strength 1.5, 4 epochs)                                        (5.7 h, measured)
"""
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time

STUDENT = ("Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e")
TEACHER = ("Qwen/Qwen3-4B", "1cfa9a7208912126459214e8b04321603b3df60c")
KIT = os.environ.get("KIT", "../small_brain_big_reasoning_starter_kit")
TMP = os.environ.get("BIG", "/kaggle/tmp")               # large files that need not be kept
ALPHAS = (0, 0.5, 1)
T0 = time.time()


def say(*x):
    print(f"[{(time.time() - T0) / 60:6.1f} min]", *x, flush=True)


def sh(jobs):
    """Run commands side by side, one GPU each, or one after the other on a single GPU; stop everything if one fails."""
    import torch
    if len(jobs) > 1 and torch.cuda.device_count() < 2:
        for j in jobs:
            sh([j])
        return
    ps = []
    for i, (cmd, log) in enumerate(jobs):
        env = {**os.environ, "PYTHONUTF8": "1"}
        if len(jobs) > 1:
            env["CUDA_VISIBLE_DEVICES"] = str(i % 2)
        os.makedirs("runs/console", exist_ok=True)
        f = open(f"runs/console/{log}.txt", "a", encoding="utf-8")
        say("start", log)
        ps.append((subprocess.Popen([sys.executable, *map(str, cmd)], stdout=f, stderr=subprocess.STDOUT, env=env), log))
    for p, log in ps:
        if p.wait():
            for q, _ in ps:
                q.terminate()
            tail = open(f"runs/console/{log}.txt", encoding="utf-8", errors="replace").read()[-3000:]
            raise SystemExit(f"{log} failed:\n{tail}")
        say("done ", log)


def model(repo_rev):
    from huggingface_hub import snapshot_download
    return snapshot_download(repo_rev[0], revision=repo_rev[1])


def merged(name, adapter, alpha):
    out = f"{TMP}/{name}"
    if not os.path.exists(f"{out}/base/tokenizer_config.json"):
        sh([(["merge.py", "--base", model(STUDENT), "--adapter", adapter or "-", "--alpha", alpha, "--out", f"{out}/base"], f"merge-{name}")])
    return out


def judge(items, data="gate", votes=1):
    """items: name -> (weights dir, extra flags). Scores with the official script; returns name -> score text."""
    todo = [(n, w, x) for n, (w, x) in items.items() if not os.path.exists(f"runs/{data}/{n}/score.txt")]
    for i in range(0, len(todo), 2):
        sh([(["solve.py", "--input", f"data/{data}.jsonl", "--output-dir", f"runs/{data}/{n}", "--weights-dir", w, "--votes", votes, *x], f"{data}-{n}")
            for n, w, x in todo[i:i + 2]])
        for n, _, _ in todo[i:i + 2]:
            txt = subprocess.run([sys.executable, f"{KIT}/evaluate.py", f"runs/{data}/{n}/predictions.csv", f"data/{data}.jsonl", "--details"],
                                 check=True, capture_output=True, text=True).stdout
            open(f"runs/{data}/{n}/score.txt", "w").write(txt)
    out = {}
    for n in items:
        out[n] = open(f"runs/{data}/{n}/score.txt").read()
        info = json.load(open(f"runs/{data}/{n}/run_info.json"))
        print(f"\n== {data} / {n}: {info['engine']}, {info['mean_generated_tokens']:.0f} tokens per puzzle, {info['wall_seconds']:.0f}s\n{out[n]}", flush=True)
    return out


def objective(txt):
    return float(re.search(r"OBJECTIVE: ([\d.]+)", txt).group(1))


def attempts():
    """Student attempts on every training puzzle, then teacher attempts where the student never succeeds."""
    os.makedirs("runs", exist_ok=True)
    for f in glob.glob("data/attempts-*.jsonl"):             # published attempts: no need to sample again
        if not os.path.exists(to := f"runs/{os.path.basename(f)[9:]}"):
            shutil.copy(f, to)
    n = len(open("data/train_puzzles.jsonl", encoding="utf-8").read().splitlines())
    parts = [f"runs/student{i}.jsonl" for i in (0, 1)]
    count = lambda ps: sum(sum(1 for _ in open(p, encoding="utf-8")) for p in ps if os.path.exists(p))  # noqa: E731
    if count(parts) < n:
        sh([(["sample.py", "--model", model(STUDENT), "--input", "data/train_puzzles.jsonl", "--out", p, "--shard", f"{i}/2"], f"student{i}")
            for i, p in enumerate(parts)])
    pick("runs/first.jsonl", [], "--need", "runs/need.txt")
    need = len(open("runs/need.txt").read().split())
    tea = [f"runs/teacher{i}.jsonl" for i in (0, 1)]
    if count(tea) < need:
        sh([(["sample.py", "--model", model(TEACHER), "--input", "data/train_puzzles.jsonl", "--ids", "runs/need.txt", "--tries", 4, "--out", p,
              "--shard", f"{i}/2"], f"teacher{i}") for i, p in enumerate(tea)])
    return tea


def pick(out, teacher, *extra):
    cmd = [sys.executable, "pick.py", "--student", "runs/student0.jsonl", "runs/student1.jsonl", "--teacher", *teacher, "--kit", KIT, "--out", out, *map(str, extra)]
    txt = subprocess.run(cmd, check=True, capture_output=True, text=True, env={**os.environ, "PYTHONUTF8": "1"}).stdout
    open(out + ".log", "w", encoding="utf-8").write(txt)
    print(txt, flush=True)
    return sum(1 for _ in open(out, encoding="utf-8"))


def train(name, data, *extra):
    if not os.path.exists(f"runs/{name}/logs/run_summary.json"):
        import torch
        g = max(1, torch.cuda.device_count())
        sh([(["-m", "torch.distributed.run", "--nproc_per_node", g, "train_sft.py", "--model", model(STUDENT), "--train", data, "--out", f"runs/{name}", *extra], f"train-{name}")])
    return f"runs/{name}/adapter"


def sample():
    print("attempt files:", attempts())
    pick("runs/first.jsonl", glob.glob("runs/teacher*.jsonl"))


def full():
    base = merged("a0", None, 0)
    tea = attempts()
    pick("runs/sft.jsonl", tea)
    adapter = train("sft", "runs/sft.jsonl")
    dirs = {f"a{x}": base if x == 0 else merged(f"a{x}", adapter, x) for x in ALPHAS}
    scores = {n: objective(t) for n, t in judge({n: (d, []) for n, d in dirs.items()}).items()}
    best = max((n for n in scores if n != "a0"), key=scores.get)   # the untrained model would earn no points
    say("gate objective:", scores, "-> ship", best)
    if scores[best] <= scores["a0"]:
        say("WARNING: training did not beat the untrained model on the gate; look at the scores before submitting")
    final = "weights/base"
    shutil.rmtree("weights", ignore_errors=True)
    shutil.copytree(f"{dirs[best]}/base", final)
    judge({"final-voted": ("weights", [])}, votes=7)
    judge({"a0": (base, []), "final": ("weights", [])}, data="audit")   # opened once, after every choice is made
    shutil.rmtree("logs", ignore_errors=True)
    shutil.copytree("runs/sft/logs", "logs")
    info = json.load(open("runs/gate/final-voted/run_info.json"))
    json.dump({"chosen": best, "gate_objective": scores, "student": STUDENT, "teacher": TEACHER, "weight_sha256": info["weight_sha256"],
               "n_params": info["n_params"], "pipeline_minutes_this_session": round((time.time() - T0) / 60)}, open("logs/final_weights.json", "w"), indent=1)
    print(open("logs/final_weights.json").read())


def ablate():
    assert os.path.exists("runs/gate/a1/score.txt") and os.path.exists("runs/sft/adapter"), "attach the output of the full run first"
    base, tea = merged("a0", None, 0), attempts()
    # Same number of examples for every variant, so only the KIND of data differs.
    sizes = {m: pick(f"runs/{m}.jsonl", tea, "--mode", m) for m in ("full", "gold", "oneskin", "noselect")}
    n = min(sizes.values())
    say("examples per variant:", n)
    dirs = {}
    for m in sizes:
        pick(f"runs/{m}-eq.jsonl", tea, "--mode", m, "--n", n)
        dirs[f"abl-{m}"] = (merged(f"abl-{m}", train(f"abl-{m}", f"runs/{m}-eq.jsonl"), 1), [])
    judge(dirs)
    # Would stronger training help? Only a candidate that beats the submitted model without voting gets a voted run.
    cand = {"a1.5": merged("a1.5", "runs/sft/adapter", 1.5), "e4": merged("e4", train("sft-e4", "runs/sft.jsonl", "--epochs", 4), 1)}
    scores = {n: objective(t) for n, t in judge({n: (d, []) for n, d in {"a0": base, "a1": None, **cand}.items()}).items()}
    say("gate objective without voting:", scores)
    best = max(cand, key=scores.get)
    voted = {"a0-voted": (base, [])}                         # how much of the gain is voting alone?
    if scores[best] > scores["a1"]:
        voted[f"{best}-voted"] = (cand[best], [])
    judge(voted, votes=7)


def baseline():
    base = merged("a0", None, 0)
    judge({"a0": (base, []), "a0-thinking": (base, ["--thinking"])})


if __name__ == "__main__":
    {"baseline": baseline, "sample": sample, "full": full, "ablate": ablate}[sys.argv[1]]()
    say("finished", sys.argv[1])
