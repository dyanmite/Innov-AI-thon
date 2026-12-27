"""Self-checks for inference, selection and training. python test_pipeline.py unit | toy DIR (a tiny random model, end to end)"""
import json
import os
import subprocess
import sys

KIT = "../small_brain_big_reasoning_starter_kit"


def unit():
    from solve import canon, extract_answer, vote
    assert extract_answer("x\nANSWER: ") == "" == extract_answer("") == extract_answer("no answer")      # official scorer crashes on the first
    assert extract_answer("**Answer**: 5\nFinal Answer:\nANSWER: 7") == "7"
    assert canon("1.5") != canon("15") and canon("-3") != canon("3") and canon("12.50") == canon("12.5") and canon("1,200") == canon("1200")
    assert canon("North East") == canon("north-east.") and canon("07:45") != canon("7:54") and canon("**Ravi**.") == canon("ravi")
    assert vote(["A", "B", "b"]) == ("B", 2) and vote(["A", "B"]) == ("A", 1) and vote(["", ""]) == ("", 0) and vote(["", "C"]) == ("C", 1)
    sys.path.insert(0, KIT)
    from evaluate import extract_answer as official
    for t in ("ANSWER: 3 km", "Answer - x\nanswer: Tue", "ANSWER: ANSWER: 4", "a\nANSWER:\nRohan\n"):
        assert extract_answer(t) == official(t), t

    argv, sys.argv = sys.argv, ["pick.py"]
    from pick import clean
    sys.argv = argv
    assert clean("work\n\n### Final Answer:\n**ANSWER: 5**") == clean("work\nANSWER: 5") == clean("work\n---\n**Answer:** 5\n") == "work\n\nANSWER: 5"
    assert clean("ANSWER: 5\nmore work") == clean("") == ""

    # selection: mastered, partly solved, rescued by teacher, rescued by official solution, unsolved
    os.makedirs("runs/unit", exist_ok=True)
    body = "Reasoning step that is long enough to count as real working for this check. " * 2
    puz, stu, tea = [], [], []
    good, bad = f"{body}\nANSWER: 5", f"{body}\nANSWER: 6"
    for i, (fam, ok, teach, sol) in enumerate([("a", 8, 0, None), ("b", 3, 0, None), ("c", 0, 1, None), ("d", 0, 0, good), ("e", 0, 0, None)]):
        for k in (0, 1):
            p = {"id": f"{i}-{k}", "sid": str(i), "skin": k, "family": fam, "answer_type": "integer", "question": "q", "answer": "5"}
            puz.append({**p, "solution": sol} if sol else p)
            n = min(4, max(0, ok - 4 * k))
            stu.append({"id": p["id"], "samples": [{"text": good if j < n else bad, "n_tokens": 50 + j, "stop": True} for j in range(4)]})
            tea.append({"id": p["id"], "samples": [{"text": good if teach else bad, "n_tokens": 60, "stop": True}]})
    for name, x in (("puz", puz), ("stu", stu), ("tea", tea)):
        with open(f"runs/unit/{name}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r) + "\n" for r in x)
    cmd = [sys.executable, "pick.py", "--puzzles", "runs/unit/puz.jsonl", "--student", "runs/unit/stu.jsonl", "--teacher", "runs/unit/tea.jsonl",
           "--kit", KIT, "--out", "runs/unit/sft.jsonl", "--need", "runs/unit/need.txt"]
    print(subprocess.run(cmd, check=True, capture_output=True, text=True).stdout)
    src = {(r["family"], r["source"]) for r in map(json.loads, open("runs/unit/sft.jsonl", encoding="utf-8"))}
    assert src == {("b", "student"), ("c", "teacher"), ("d", "official")}, src
    assert open("runs/unit/need.txt").read().split() == ["2-0", "2-1", "4-0", "4-1"]   # "d" has a worked solution
    print("unit checks passed")


def toy(d):
    """Tiny random Qwen3 with a locally built tokenizer: proves the plumbing, says nothing about quality."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM, GenerationConfig
    rows = [json.loads(x) for x in open("data/train_puzzles.jsonl", encoding="utf-8")]
    t = Tokenizer(models.BPE())
    t.pre_tokenizer, t.decoder = pre_tokenizers.ByteLevel(add_prefix_space=False), decoders.ByteLevel()
    t.train_from_iterator([r["question"] for r in rows[:800]], trainers.BpeTrainer(
        vocab_size=2000, special_tokens=["<|endoftext|>", "<|im_start|>", "<|im_end|>"], initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tok = PreTrainedTokenizerFast(tokenizer_object=t, eos_token="<|im_end|>", pad_token="<|endoftext|>")
    tok.chat_template = ("{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
                         "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")
    m = Qwen3ForCausalLM(Qwen3Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                                     num_key_value_heads=2, head_dim=16, tie_word_embeddings=True, max_position_embeddings=4096,
                                     eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id, bos_token_id=None))
    m.generation_config = GenerationConfig(eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
    m.save_pretrained(f"{d}/toy")
    tok.save_pretrained(f"{d}/toy")
    off = [r for r in rows if r.get("solution")][:240]
    with open(f"{d}/sft.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps({"question": r["question"], "response": r["solution"]}, ensure_ascii=False) + "\n" for r in off)
    gate = [json.loads(x) for x in open("data/gate.jsonl", encoding="utf-8")][::60]
    with open(f"{d}/gate.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in gate)
    with open(f"{d}/inputs.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps({"id": r["id"], "question": r["question"]}, ensure_ascii=False) + "\n" for r in gate)

    def run(*c):
        p = subprocess.run([sys.executable, *c], capture_output=True, text=True, encoding="utf-8")
        print("$", " ".join(c[:2]), "->", p.returncode, "|", " / ".join(p.stdout.strip().splitlines()[-4:])[-420:], flush=True)
        assert p.returncode == 0, p.stderr[-2500:]
    run("train_sft.py", "--model", f"{d}/toy", "--train", f"{d}/sft.jsonl", "--out", f"{d}/run", "--epochs", "1", "--rank", "4")
    assert {"train_config.json", "log_history.jsonl", "run_summary.json"} <= set(os.listdir(f"{d}/run/logs"))
    for alpha in ("0.5", "1"):
        run("merge.py", "--base", f"{d}/toy", "--adapter", f"{d}/run/adapter", "--alpha", alpha, "--out", f"{d}/w{alpha}/base")
    from safetensors.torch import load_file
    a, b, c = (load_file(f"{d}/{x}/model.safetensors") for x in ("toy", "w0.5/base", "w1/base"))
    k = "model.layers.0.mlp.up_proj.weight"
    half, full = (b[k].float() - a[k].float()).norm(), (c[k].float() - a[k].float()).norm()
    assert full > 0 and abs(half / full - .5) < .05, (half, full)
    run("solve.py", "--input", f"{d}/inputs.jsonl", "--output-dir", f"{d}/out", "--weights-dir", f"{d}/w1", "--votes", "3")
    run(f"{KIT}/evaluate.py", f"{d}/out/predictions.csv", f"{d}/gate.jsonl")
    run(f"{KIT}/validate.py", f"{d}/out/predictions.csv", f"{d}/inputs.jsonl", f"{d}/out/generations.jsonl")
    run("sample.py", "--model", f"{d}/w1/base", "--input", f"{d}/gate.jsonl", "--out", f"{d}/s.jsonl", "--tries", "2")
    n = sum(1 for _ in open(f"{d}/s.jsonl", encoding="utf-8"))
    with open(f"{d}/s.jsonl", "a", encoding="utf-8") as f:
        f.write('{"id": "cut off')                        # a session that died while writing
    run("sample.py", "--model", f"{d}/w1/base", "--input", f"{d}/gate.jsonl", "--out", f"{d}/s.jsonl", "--tries", "2")
    assert n == len(gate) == sum(1 for _ in open(f"{d}/s.jsonl", encoding="utf-8"))
    print("end-to-end checks passed")


if __name__ == "__main__":
    unit() if sys.argv[1] == "unit" else toy(sys.argv[2])
