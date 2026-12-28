# Many Skins, One Skeleton

Entry for *Small Brain, Big Reasoning* (Innov-AI-tion 2027). Base model: Qwen3-1.7B (1.72B parameters, Apache-2.0).

**Idea.** The kit's own fine-tune scores below the untrained model because it learns the wording of the 8 public families and
loses skill on unseen ones. We let the model learn mostly from its own correct solutions, on puzzles told in more than one story,
and we choose the final model on puzzle types it never saw.

1. **Skeleton and skins.** A generator fixes a logical skeleton with exactly one answer and writes it as two different stories.
2. **Pass rate decides.** The untrained model tries each skeleton 8 times across its skins. Always right: dropped. Sometimes right:
   its own shortest right solution is kept (only the answer line is tidied). Never right: a verified solution from Qwen3-4B, or the official one if there is one.
3. **Stranger gate.** 10 puzzle types and difficulty 7 are never trained on. They, not the public dev set, choose the
   strength of the fine-tune (0, 0.5 or 1 times the LoRA update). Four more types are scored once, at the very end.

## Results
Contest objective on our 1,200-puzzle gate (one standard error is about 0.014). All scores by puzzle type are in `results/`.

| Model | One answer | With voting |
|---|---|---|
| Untrained Qwen3-1.7B | 0.271 | 0.321 |
| **Submitted model** | 0.300 | **0.351** |

Ablations at equal size (1,599 examples, one answer): full method 0.290, official solutions 0.196, one story per skeleton 0.298, no
pass-rate selection 0.295. So the model's own solutions are what matters; two stories and pass-rate selection made no measurable difference.

## Set up and run
Needs Linux and one NVIDIA GPU; we ran it on Kaggle's 16 GB T4.

1. `pip install -r requirements.txt` (this also installs PyTorch and transformers).
2. Download the model from [Kaggle, `small-brain-weights`, version 1](https://www.kaggle.com/datasets/jashtrehan/small-brain-weights/versions/1)
   (1,720,574,976 parameters; SHA-256 in `logs/final_weights.json`) and put its `base` folder in `weights/`.
3. `python demo.py` solves two example puzzles. For a full run, use the command under [Inference](#inference). Each input line is `{"id": "...", "question": "..."}`; answers go to `out/predictions.csv`.

## Reproduce (Kaggle, T4 x2, internet on)
1. `python make_upload.py`, then upload `upload/small-brain-code.zip` as a **private** Kaggle dataset named `small-brain-code`.
2. Import `kaggle.ipynb`, attach the dataset, set `STAGE` and use *Save & Run All*. Stages: `baseline`, `full`, `ablate`.
   The attempts are already in `data/attempts-*.jsonl`, so `full` starts with the selection. To make them again, delete those files;
   ours were sampled in 3.1 hours on one Colab GPU with `colab.ipynb`. The model itself is trained on Kaggle.
3. `full` leaves the final model in `weights/base` and the required logs in `logs/`. Its hash is in `logs/final_weights.json`.
4. `ablate` needs the output of `full` attached as an input (Add Input -> Notebook Output). It also scores the untrained model with voting
   and tries two stronger trainings.

An interrupted run continues when its output is attached to the next one. Sampling on GPUs is not bit-exact, so all 51,192
student and 5,168 teacher attempts are published in `data/`; `pick.py` turns them into the same training file every time.

## Inference
`python solve.py --input test_inputs.jsonl --output-dir out/ --weights-dir weights/`

One prompt for every puzzle and no code that reads the puzzle. A greedy answer for all puzzles is saved first. Then up to 6 more
samples are drawn until one answer has 3 votes, and no round starts that could end after 80 minutes. If vLLM fails, transformers is used.

## Files
| File | Purpose |
|---|---|
| `gen_core.py`, `gen_public.py`, `gen_other.py` | puzzle generators and the constraint solver that proves answers unique |
| `build_data.py` | writes `data/` (training puzzles, gate, audit) |
| `sample.py`, `pick.py` | attempts, and selection by pass rate |
| `train_sft.py`, `merge.py` | LoRA training (adapted from the starter kit), merge at a chosen strength |
| `solve.py` | submission script |
| `demo.py` | runs `solve.py` on two puzzles and shows the answers |
| `logs/`, `results/` | training logs of the submitted model, and all scores |
| `run.py`, `kaggle.ipynb`, `colab.ipynb`, `publish.ipynb`, `make_upload.py` | the whole pipeline and the upload of the model |
| `test_gen.py`, `test_pipeline.py` | self-checks |

## Data and models used
- Starter-kit data (1,600 training puzzles; 400 dev puzzles for the gate).
- Our generators: 8 public families at difficulty 4-6, plus 21 other types.
- [Reasoning Gym](https://github.com/open-thought/reasoning-gym) 0.1.25, Apache-2.0: 11 types.
- Qwen3-1.7B (student) and Qwen3-4B (teacher), both Apache-2.0, revisions pinned in `run.py`.

## Checks
The family-relation engine reproduces all 4,191 statement-style blood-relation answers in the official training set. The
constraint solver agrees with brute force on 60 random puzzles. Run `python test_gen.py blood` to repeat both.
