"""Write base + alpha * adapter as one plain model (fp16), so inference needs no adapter.

python merge.py --base DIR --adapter runs/sft/adapter --alpha 0.5 --out weights/base
"""
import argparse

import torch
from peft import PeftModel
from peft.tuners.lora import LoraLayer
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    for x in ("base", "adapter", "out"):
        ap.add_argument(f"--{x}", required=True)
    ap.add_argument("--alpha", type=float, required=True)
    a = ap.parse_args()
    model = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.float32)
    if a.alpha:
        model = PeftModel.from_pretrained(model, a.adapter)
        for m in model.modules():
            if isinstance(m, LoraLayer):
                m.scaling = {k: v * a.alpha for k, v in m.scaling.items()}
        model = model.merge_and_unload(safe_merge=True)
    model.to(torch.float16).save_pretrained(a.out, max_shard_size="10GB")
    AutoTokenizer.from_pretrained(a.base).save_pretrained(a.out)
    print(f"alpha {a.alpha}: {sum(p.numel() for p in model.parameters()):,} parameters -> {a.out}")


if __name__ == "__main__":
    main()
