# ImageEval 2026 Task 1b — code

Zero-shot / adapter inference for hallucination-detection (image + 3 statements →
pick the one grounded statement). See `../PROJECT_KNOWLEDGE.md` for the task, metric,
and strategy. Key fact: always output **exactly one `true`**, so CI = 1 − selection
accuracy and CFHR = 0.

## Setup (GPU server, reuse your SHROOM venv)
```bash
mkdir -p /scratch2/yamin-internship/ArabicNLPTask1B && cd $_
# upload this repo here (the ImageEval2026-tasks-github repo + this code/ folder)
source /scratch2/yamin-internship/venv/bin/activate
pip install -r code/requirements.txt
export HF_HOME=/scratch2/yamin-internship/hf_cache   # reuse the same cache as SHROOM (Qwen already there)
```

## 1. Zero-shot baseline (start here)
Score locally on labelled **dev** first (prints selection accuracy = 1 − CI):
```bash
CUDA_VISIBLE_DEVICES=1 python code/infer.py --lang en --split dev \
  --model Qwen/Qwen2.5-VL-7B-Instruct --out ../runs/dev_en_7b
```
Then the official scorer for the exact leaderboard numbers:
```bash
python ImageEval2026-tasks-github/task1/scorer/score.py --task 1b \
  --gold ImageEval2026-tasks-github/task1/data/task1b/dev_en.jsonl \
  --pred ../runs/dev_en_7b/prediction.csv
```
Compare to the 3B baseline (dev-phase devtest CI 0.31 EN). The 7B + exactly-one-true
should be much lower CI already.

## 2. Try the 32B (bigger = better selection), 4-bit on one 80GB GPU
```bash
CUDA_VISIBLE_DEVICES=0 python code/infer.py --lang en --split dev \
  --model Qwen/Qwen2.5-VL-32B-Instruct --load-in-4bit --out ../runs/dev_en_32b
```

## 3. Generate the blind-test submission and upload
```bash
CUDA_VISIBLE_DEVICES=1 python code/infer.py --lang en --split test \
  --model Qwen/Qwen2.5-VL-7B-Instruct --out ../runs/test_en_7b
python ImageEval2026-tasks-github/task1/format_checker/check_format.py --task 1b \
  --pred ../runs/test_en_7b/prediction.csv
# upload ../runs/test_en_7b/prediction_en.zip to Codabench 17051 (EN) / 17050 (MSA)
```
Test phase: **5 submissions total, best counts** — so validate on dev first, submit your
best config. Do the same with `--lang msa`.

## Notes
- `scores.npy` (n_items × 3 grounded scores) is saved for every run so we can **ensemble**
  models later by averaging scores before the argmax.
- Higher `--max-pixels` (e.g. `--max-pixels $((1280*28*28))`) gives more image detail on a
  big GPU; helps fine-grained cultural items. Costs memory/time.
- Next steps after zero-shot: LoRA fine-tune on the 3000 train items (selection), and a
  multi-model score-averaging ensemble.
