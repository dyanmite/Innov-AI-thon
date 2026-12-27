"""Build upload/small-brain-code.zip (our code + data + the starter kit) for a private Kaggle dataset, kaggle.ipynb and colab.ipynb (one GPU)."""
import json
import os
import zipfile

KIT = "../small_brain_big_reasoning_starter_kit"
CELLS = [
    ("markdown", "# Many Skins, One Skeleton\nSettings: Accelerator **GPU T4 x2**, Internet **On**. Add the private dataset `small-brain-code`.\n"
                 "To continue an earlier run, also add that run's output (Add Input -> Notebook Output). Then *Save Version -> Save & Run All*."),
    ("code", 'STAGE = "baseline"   # "baseline" first, then "full", then "ablate"'),
    ("code", """import glob, os, shutil, subprocess, sys
W = "/kaggle/working/code"
if not os.path.exists(W):
    src = [p for p in glob.glob("/kaggle/input/**/submission/run.py", recursive=True) if "/working/" not in p]
    assert src, "add the small-brain-code dataset as input"
    shutil.copytree(os.path.dirname(os.path.dirname(src[0])), W)
S = f"{W}/submission"
old = [p for p in glob.glob("/kaggle/input/**/runs", recursive=True) if os.path.isdir(p)]
if old:                                   # results of an earlier session: finished steps are skipped
    shutil.copytree(sorted(old)[-1], f"{S}/runs", dirs_exist_ok=True)
    print("continuing from", sorted(old)[-1])
os.makedirs("/kaggle/tmp", exist_ok=True)
subprocess.run("nvidia-smi && df -h /kaggle/working /kaggle/tmp && free -g", shell=True)"""),
    ("code", "!pip install -q vllm==0.32.0 peft==0.22.0 2>&1 | tail -5\n"
             "!python -c \"import torch, vllm, transformers, peft; print(torch.__version__, vllm.__version__, transformers.__version__, peft.__version__, torch.cuda.device_count(), 'GPUs'); assert torch.cuda.device_count() == 2\""),
    ("code", "!cd {S} && {sys.executable} run.py {STAGE}\n"
             "shutil.rmtree('/kaggle/working/code/submission/__pycache__', ignore_errors=True)\n"
             "assert _exit_code == 0, 'see the message above; the finished steps are saved in runs/'"),
]
COLAB = [
    ("markdown", "# Many Skins, One Skeleton: sampling on Colab\nMakes the training data. Runtime -> Change runtime type -> **L4 GPU** (a T4 works but is much slower), then Runtime -> Run all. "
                 "Allow Google Drive (results are kept there) and choose `small-brain-code.zip` when asked. Keep the tab open."),
    ("code", 'STAGE = "sample"'),
    ("code", """import os, subprocess, sys
assert subprocess.run("nvidia-smi", shell=True).returncode == 0, "Runtime -> Change runtime type -> L4 GPU"
from google.colab import drive, files
drive.mount("/content/drive")
S, KEEP = "/content/code/submission", "/content/drive/MyDrive/small-brain-runs"
if not os.path.exists(S):
    name = next(iter(files.upload()))
    subprocess.run(["unzip", "-q", name, "-d", "/content/code"], check=True)
os.makedirs(KEEP, exist_ok=True)
if not os.path.lexists(f"{S}/runs"):
    os.symlink(KEEP, f"{S}/runs")         # finished steps survive a disconnect
os.environ['BIG'] = '/content/big'"""),
    ("code", "!pip install -q vllm==0.32.0 peft==0.22.0 2>&1 | tail -5\n"
             "!python -c \"import torch, vllm, transformers, peft; print(torch.__version__, vllm.__version__, transformers.__version__, peft.__version__); assert torch.cuda.is_available()\"\n"
             "assert _exit_code == 0, 'install problem: send me the lines above'"),
    ("code", "!cd {S} && {sys.executable} run.py {STAGE}\n"
             "!grep -h 'vLLM unavailable' {S}/runs/console/*.txt"),
]


def notebook(path, cells):
    nb = {"nbformat": 4, "nbformat_minor": 5, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                                                           "language_info": {"name": "python"}},
          "cells": [{"cell_type": t, "id": f"c{i}", "metadata": {}, "source": s, **({"outputs": [], "execution_count": None} if t == "code" else {})}
                    for i, (t, s) in enumerate(cells)]}
    json.dump(nb, open(path, "w", encoding="utf-8"), indent=1)


def main():
    notebook("kaggle.ipynb", CELLS)
    notebook("colab.ipynb", COLAB)
    os.makedirs("upload", exist_ok=True)
    with zipfile.ZipFile("upload/small-brain-code.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(os.listdir(".")):
            if f.endswith((".py", ".txt", ".md")):
                z.write(f, f"submission/{f}")
        for f in sorted(os.listdir("data")):
            z.write(f"data/{f}", f"submission/data/{f}")
        for root, _, files in os.walk(KIT):
            for f in files:
                if "__pycache__" not in root:
                    p = os.path.join(root, f)
                    z.write(p, os.path.relpath(p, ".."))
    print("upload/small-brain-code.zip", os.path.getsize("upload/small-brain-code.zip") // 2**20, "MB")


if __name__ == "__main__":
    main()
