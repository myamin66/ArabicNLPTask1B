# Dynamos @ ImageEval 2026 — Task 1b (Hallucination Detection)

Code for our submission to **ImageEval 2026 Task 1b (AynVQA): image-grounded
hallucination detection**, in **English** and **Modern Standard Arabic (MSA)**.

Given an image and **three statements** about it — exactly one of which is
grounded (true) and the other two culturally plausible but hallucinated — the
system predicts `true`/`false` for each statement.

**Final official leaderboard results (Contrastive Instability, lower is better):**

| Track | CI ↓ | Rank |
|---|---|---|
| English | **0.033** | 2nd of 8 |
| MSA | **0.056** | 3rd of 6 |

Paper: *Dynamos at ImageEval 2026 Shared Tasks: Metric-Aligned Selection and
Cross-Family Ensembling for Vision-Language Hallucination Detection in English
and Arabic.*

---

## Approach in one minute

The official metric (Contrastive Instability, CI) reduces **exactly** to
`1 − (accuracy of picking the grounded statement)` once you always output
exactly one `true` label per item. So the task becomes a **3-way selection
problem**, and the whole pipeline is built around ranking the three statements
and picking the best one.

1. **Score each statement** with Qwen2.5-VL by reading token log-probabilities
   directly (no free-form generation):
   - *per-statement* framing: `logit(True) − logit(False)` for one statement;
   - *joint* framing: first-token logits over digits `0/1/2` for all three at
     once (one forward pass).
2. **Fine-tune** Qwen2.5-VL (7B and 32B, LoRA/QLoRA) on the joint selection
   objective — the single biggest improvement.
3. **Ensemble** several adapters by softmax-averaging their score vectors, then
   argmax. Our best systems mix model families (7B-majority + a minority of 32B),
   which generalised better to the blind test than either family alone.

---

## Repository layout

```
code/
  infer.py         # zero-shot / adapter inference -> prediction CSV + scores.npy
  ensemble.py      # softmax-average several infer.py runs -> submission
  train_1b.py      # LoRA/QLoRA fine-tune (joint selection framing)
  requirements.txt
```

Data is streamed from the HuggingFace dataset
[`QCRI/AynVQA-ArabicNLP26`](https://huggingface.co/datasets/QCRI/AynVQA-ArabicNLP26)
(gold test labels also released at
[`QCRI/ImageEval-ArabicNLP26`](https://huggingface.co/datasets/QCRI/ImageEval-ArabicNLP26)).

---

## Setup

```bash
pip install -r code/requirements.txt
# Also required, installed separately to match your CUDA build:
pip install torch --index-url https://download.pytorch.org/whl/cu121   # or your CUDA
pip install peft                                                       # LoRA/QLoRA

# Recommended: set an HF token to avoid shared-IP rate limits (HTTP 429)
export HF_TOKEN=hf_xxx
```

Tested with Python 3.10, `transformers>=4.49`, on a single 80 GB GPU (7B in bf16;
32B via 4-bit NF4 / QLoRA).

---

## Usage

### 1. Zero-shot / adapter inference (`infer.py`)

Score a split and write `prediction.csv`, `prediction_<lang>.zip`, and
`scores.npy` (+`ids.npy`, used for ensembling). On labelled splits it also
prints selection accuracy and CI.

```bash
# zero-shot 7B on the dev split (English)
python code/infer.py --lang en --split dev \
  --model Qwen/Qwen2.5-VL-7B-Instruct --out runs/dev_en_7b

# blind test with a fine-tuned adapter, joint framing
python code/infer.py --lang msa --split test \
  --model Qwen/Qwen2.5-VL-7B-Instruct --method joint \
  --adapter runs/ft_7b/best --out runs/test_msa_ft

# 32B via QLoRA (4-bit), higher image resolution
python code/infer.py --lang en --split test \
  --model Qwen/Qwen2.5-VL-32B-Instruct --load-in-4bit --method joint \
  --adapter runs/ft_32b/best --max-pixels $((1024*28*28)) --out runs/test_en_32b
```

Key flags: `--method {perstatement,joint}`, `--adapter <lora_dir>`,
`--load-in-4bit`, `--max-pixels`, `--max-items`.

### 2. Fine-tuning (`train_1b.py`)

LoRA/QLoRA supervised fine-tuning with the joint selection framing (target = the
grounded statement's digit; loss masked to that single token). Pools English +
MSA into one multilingual training set; evaluates each epoch and saves the best
adapter to `<out>/best`.

```bash
# 7B, train split only, 3 seeds -> ensemble members
for S in 42 43 44; do
  python code/train_1b.py --langs en msa --train-splits train --eval-split devtest \
    --out runs/ft_7b_s$S --model Qwen/Qwen2.5-VL-7B-Instruct \
    --epochs 3 --grad-accum 8 --lr 1e-4 --bf16 --seed $S
done

# 32B QLoRA, train+dev
python code/train_1b.py --langs en msa --train-splits train dev --eval-split devtest \
  --out runs/ft_32b --model Qwen/Qwen2.5-VL-32B-Instruct \
  --epochs 2 --grad-accum 16 --lr 1e-4 --bf16 --load-in-4bit --seed 42
```

Key flags: `--train-splits` (e.g. `train` or `train dev`), `--eval-split`
(e.g. `devtest`), `--lora-r`, `--lora-alpha`, `--max-pixels`, `--load-in-4bit`.
Reuses the gradient-checkpointing fix (`use_reentrant=False` +
`enable_input_require_grads`) needed for LoRA gradients under checkpointing.

### 3. Ensembling (`ensemble.py`)

Softmax-normalise each run's `scores.npy` per item, weighted-average across runs,
argmax → submission. Optionally score locally against gold.

```bash
# our final English recipe: 5x7B (train-only) + 1x hi-res 32B, equal weight
python code/ensemble.py --lang en --out runs/final_en \
  --runs runs/test_en_s42 runs/test_en_s43 runs/test_en_s44 \
         runs/test_en_s48 runs/test_en_s49 runs/test_en_hires

# score an ensemble on labelled devtest (gold pulled from HF)
python code/ensemble.py --lang msa --gold-split devtest --out runs/dt_msa \
  --runs runs/dt_msa_32b runs/dt_msa_s101 runs/dt_msa_s102 --weights 3 1 1
```

Key flags: `--runs` (list of `infer.py` output dirs), `--weights`,
`--gold-split {dev,devtest}` (local CI), `--raw` (average raw logits instead of
softmax probs).

---

## Reproducing our submitted systems

- **English (CI 0.033):** ensemble of five 7B adapters (train-only, seeds
  42/43/44/48/49) + one higher-resolution 32B adapter (train+dev, 1024 visual
  tokens), equal weights.
- **MSA (CI 0.056):** five 32B adapters (train+dev, incl. the hi-res one) at
  weight 3 + seven 7B adapters (train-only) at weight 1.

The 32B fine-tunes look strongest on held-out data but generalise worse *alone*
on the blind test; they help most as a **minority ensemble member**. See the
paper for the full analysis.

---

## Citation

```bibtex
@inproceedings{yamin-etal-2026-dynamos,
  author    = {Yamin, Muhammad and Wahid, Sheikh Abdul and Arshad, Ali},
  title     = "{Dynamos} at {ImageEval} 2026 Shared Tasks: Metric-Aligned Selection and Cross-Family Ensembling for Vision-Language Hallucination Detection in English and Arabic",
  booktitle = {Proceedings of the Fourth Arabic Natural Language Processing Conference: Shared Tasks},
  month     = oct,
  year      = {2026},
  address   = {Budapest, Hungary},
  publisher = {Association for Computational Linguistics}
}
```
