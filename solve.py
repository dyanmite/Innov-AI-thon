"""Inference for "Small Brain, Big Reasoning".

    python solve.py --input test_inputs.jsonl --output-dir out/ --weights-dir weights/

weights/base holds one merged model (no adapter at inference). Every puzzle gets the same prompt; no code looks at the
puzzle text. First one greedy answer for every puzzle, saved to disk at once. Then, while time allows, extra samples and a
majority vote over the model's own ANSWER lines. Falls back to plain transformers if vLLM is unavailable.
"""
import argparse
import csv
import glob
import hashlib
import json
import os
import platform
import re
import struct
import time
from collections import Counter

SYSTEM = ("You are an expert at logic and aptitude puzzles. Solve the puzzle step by step, "
          "concisely. Finish with a final line of the form 'ANSWER: <answer>'.")
MAX_NEW_TOKENS = 1024
VOTES = 7                    # at most this many samples per puzzle, the greedy one included
ENOUGH = 3                   # a puzzle is settled once one answer has this many votes
TIME_LIMIT_S = 80 * 60       # no new voting round may be expected to end after this (hard limit: 120 min)
SAMPLING = {"temperature": 0.7, "top_p": 0.8, "top_k": 20}   # Qwen3's recommended non-thinking settings

# Same rule as the official scorer: the text after the LAST "ANSWER:". The scorer itself crashes on "ANSWER: " followed by
# nothing, so that case is handled here.
ANSWER_RE = re.compile(r"ANSWER[*_`]*\s*[:：]\s*(.+)", re.IGNORECASE)
NESTED_RE = re.compile(r"[*_`#\s]*(?:final\s+)?ANSWER[*_`]*\s*[:：]\s*(.+)", re.IGNORECASE)


def extract_answer(text):
    m = ANSWER_RE.findall(text or "")
    ans = (m[-1].strip().splitlines() or [""])[0].strip() if m else ""
    while n := NESTED_RE.match(ans):
        ans = n.group(1).strip()
    return ans[:64].strip()


def canon(ans):
    """Key under which two answers count as the same vote (looks only at the model's output)."""
    a = re.sub(r"[\s.,;:!]+$", "", ans.strip(" *_`\"'")).strip(" *_`\"'").lower()
    a = re.sub(r"(?<=\d),(?=\d)", "", a).replace("₹", "")
    if re.fullmatch(r"[+-]?\d+(\.\d+)?", a):
        return f"{float(a):g}" if len(a) < 7 else a
    return re.sub(r"(?<=[a-z])[\s-]+(?=[a-z])", "", a)     # North East = North-East


def vote(answers):
    """Most frequent non-empty answer; ties go to the one seen first (the greedy answer comes first)."""
    keys = [canon(a) for a in answers]
    count = Counter(k for k in keys if k)
    if not count:
        return "", 0
    best = max(count.values())
    i = next(i for i, k in enumerate(keys) if count.get(k) == best)
    return answers[i], best


def read_jsonl(path):
    with open(path, encoding="utf-8-sig") as f:
        return [json.loads(x) for x in f if x.strip()]


def make_prompt(tok, question, thinking=False):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=thinking)


class VLLM:
    def __init__(self, path, seed=0):
        from vllm import LLM
        self.llm = LLM(model=path, dtype="half", gpu_memory_utilization=0.88, max_model_len=4096, seed=seed)

    def run(self, prompts, n=1, greedy=True, seed=0):
        """-> per prompt a list of n (text, n_tokens, finished)."""
        from vllm import SamplingParams
        kw = {"temperature": 0.0} if greedy else SAMPLING
        outs = self.llm.generate(prompts, SamplingParams(n=n, max_tokens=MAX_NEW_TOKENS, seed=seed, **kw))
        return [[(c.text, len(c.token_ids), c.finish_reason == "stop") for c in o.outputs] for o in outs]


class HF:
    def __init__(self, path, seed=0):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch, self.bs = torch, 32
        self.tok = AutoTokenizer.from_pretrained(path, padding_side="left")
        self.tok.pad_token = self.tok.pad_token or self.tok.eos_token
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float16 if dev == "cuda" else torch.float32).to(dev).eval()

    def run(self, prompts, n=1, greedy=True, seed=0):
        torch, out, i = self.torch, {}, 0
        torch.manual_seed(seed)
        order = sorted(range(len(prompts)), key=lambda j: len(prompts[j]))   # batching only: less padding
        eos = self.model.generation_config.eos_token_id
        eos = set(eos if isinstance(eos, list) else [eos])
        while i < len(order):
            idx = order[i:i + self.bs]
            enc = self.tok([prompts[j] for j in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(self.model.device)
            kw = {"do_sample": False} if greedy else {"do_sample": True, **SAMPLING}
            try:
                with torch.no_grad():
                    gen = self.model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, num_return_sequences=n,
                                              pad_token_id=self.tok.pad_token_id, **kw)[:, enc["input_ids"].shape[1]:]
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if self.bs == 1:
                    raise
                self.bs //= 2
                continue
            for q, ids in enumerate(gen.tolist()):
                end = next((t + 1 for t, x in enumerate(ids) if x in eos), None)
                ids = ids[:end]
                out.setdefault(idx[q // n], []).append((self.tok.decode(ids, skip_special_tokens=True), len(ids), end is not None))
            i += len(idx)
        return [out[j] for j in range(len(prompts))]


def load_engine(path, seed=0):
    try:
        return VLLM(path, seed)
    except Exception as e:  # noqa: BLE001 - any vLLM problem must not cost the whole run
        print(f"vLLM unavailable ({type(e).__name__}: {e}); using transformers", flush=True)
        return HF(path, seed)


def weights_info(root):
    """Parameter count (tied embeddings once) and SHA-256 of every weight file, read from the files themselves."""
    tied = json.load(open(os.path.join(root, "config.json"), encoding="utf-8")).get("tie_word_embeddings", False)
    total, hashes = 0, {}
    for p in sorted(glob.glob(os.path.join(root, "**", "*.safetensors"), recursive=True)):
        h = hashlib.sha256()
        with open(p, "rb") as f:
            head = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
            f.seek(0)
            for chunk in iter(lambda: f.read(1 << 24), b""):
                h.update(chunk)
        hashes[p.replace(os.sep, "/")] = h.hexdigest()
        for name, t in head.items():
            if name != "__metadata__" and not (tied and name.startswith("lm_head")):
                n = 1
                for x in t["shape"]:
                    n *= x
                total += n
    return total, hashes


def write_outputs(out_dir, rows, gens, info):
    """predictions.csv, generations.jsonl, run_info.json; each replaced in one step, so a crash never leaves half a file."""
    def put(name, fill):
        tmp = os.path.join(out_dir, name + ".tmp")
        with open(tmp, "w", encoding="utf-8", newline="") as f:
            fill(f)
        os.replace(tmp, os.path.join(out_dir, name))

    def preds(f):
        w = csv.writer(f)
        w.writerow(["id", "answer"])
        w.writerows([r["id"], vote([extract_answer(t) for t, _, _ in gens[r["id"]]])[0]] for r in rows)

    def log(f):
        for r in rows:
            for s, (t, n, _) in enumerate(gens[r["id"]]):
                f.write(json.dumps({"id": r["id"], "sample": s, "n_tokens": n, "text": t}, ensure_ascii=False) + "\n")

    put("predictions.csv", preds)
    put("generations.jsonl", log)
    put("run_info.json", lambda f: json.dump(info, f, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--weights-dir", required=True)
    ap.add_argument("--votes", type=int, default=VOTES)
    ap.add_argument("--thinking", action="store_true", help="only for measuring the untrained model")
    a = ap.parse_args()
    t0 = time.time()
    base = os.path.join(a.weights_dir, "base")
    rows = read_jsonl(a.input)
    os.makedirs(a.output_dir, exist_ok=True)
    n_params, hashes = weights_info(base)
    assert n_params <= 2_000_000_000, f"{n_params:,} parameters"

    from transformers import AutoTokenizer
    import torch
    import transformers
    tok = AutoTokenizer.from_pretrained(base)
    prompts = {r["id"]: make_prompt(tok, r["question"], a.thinking) for r in rows}
    engine = load_engine(base)
    gens = {r["id"]: [] for r in rows}

    def save(rounds):
        n_tok = sum(n for g in gens.values() for _, n, _ in g)
        write_outputs(a.output_dir, rows, gens, {
            "n_params": n_params, "base_model": base, "adapter": None, "weight_sha256": hashes, "n_puzzles": len(rows),
            "n_answered": sum(bool(g) for g in gens.values()), "mean_generated_tokens": n_tok / max(1, len(rows)), "rounds": rounds,
            "engine": type(engine).__name__, "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
            "torch": torch.__version__, "transformers": transformers.__version__, "python": platform.python_version(),
            "wall_seconds": round(time.time() - t0, 1)})

    open_ids, slowest = [r["id"] for r in rows], 0.0
    for k in range(max(1, a.votes)):
        if k and (not open_ids or time.time() - t0 + 1.3 * slowest > TIME_LIMIT_S):
            break
        t = time.time()
        try:
            for i, g in zip(open_ids, engine.run([prompts[i] for i in open_ids], greedy=k == 0, seed=k)):
                gens[i] += g
        except Exception as e:  # noqa: BLE001 - keep the answers we already have
            if k == 0:
                raise
            print(f"voting stopped: {type(e).__name__}: {e}", flush=True)
            break
        slowest = max(slowest, time.time() - t)
        save(k + 1)
        print(f"round {k + 1}: {len(open_ids)} puzzles in {time.time() - t:.0f}s, total {time.time() - t0:.0f}s", flush=True)
        # A puzzle leaves the vote once one answer has ENOUGH votes.
        open_ids = [i for i in open_ids if vote([extract_answer(x[0]) for x in gens[i]])[1] < ENOUGH]
    print(f"parameters: {n_params:,} (limit 2,000,000,000); wrote {a.output_dir}")


if __name__ == "__main__":
    main()
