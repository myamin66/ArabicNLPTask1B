"""Ensemble several infer.py runs by averaging their per-statement grounded
scores, then pick exactly-one-true (argmax). Free — reuses the saved scores.npy.

Each run dir must contain scores.npy (n_items, 3) and ids.npy (n_items,), written
by infer.py. Scores are softmax-normalised per item per run before averaging so
different models' logit scales are comparable.

  # check on labelled dev (prints CI = 1 - selection accuracy)
  python ensemble.py --runs ../runs/ie_dev_en_7b ../runs/ie_dev_en_32b \
     --lang en --out ../runs/ens_dev_en --gold ImageEval2026-tasks-github/task1/data/task1b/dev_en.jsonl
  # blind test -> submission zip
  python ensemble.py --runs ../runs/ie_test_en_7b ../runs/ie_test_en_32b --lang en --out ../runs/ens_test_en
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import zipfile

import numpy as np


def softmax(x):
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="infer.py output dirs (scores.npy + ids.npy)")
    ap.add_argument("--weights", nargs="+", type=float, default=None, help="per-run weights (default equal)")
    ap.add_argument("--lang", required=True, choices=["en", "msa"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--gold", default=None, help="labelled jsonl for local CI (optional)")
    ap.add_argument("--gold-split", default=None,
                    help="load labelled gold from HF for this split (e.g. devtest, dev) via --lang; overrides --gold")
    ap.add_argument("--raw", action="store_true", help="average raw logit scores instead of softmax probs")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    weights = args.weights or [1.0] * len(args.runs)
    assert len(weights) == len(args.runs)

    # build id -> averaged (3,) probability, aligning runs by id
    acc = None          # dict id -> np.array(3,)
    ref_ids = None
    for w, run in zip(weights, args.runs):
        sc = np.load(os.path.join(run, "scores.npy"))
        ids = np.load(os.path.join(run, "ids.npy"), allow_pickle=True)
        p = sc if args.raw else softmax(sc.astype(np.float64))
        d = {str(i): p[k] * w for k, i in enumerate(ids)}
        if acc is None:
            acc = d; ref_ids = [str(i) for i in ids]
        else:
            for i in d:
                if i in acc:
                    acc[i] = acc[i] + d[i]
    order = ref_ids

    rows = []
    picks = {}
    for i in order:
        pick = int(np.argmax(acc[i]))
        picks[i] = pick
        for si in range(3):
            rows.append((i, si, "true" if si == pick else "false"))

    csv_path = os.path.join(args.out, "prediction.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f); wr.writerow(["id", "statement_index", "prediction"]); wr.writerows(rows)
    with zipfile.ZipFile(os.path.join(args.out, f"prediction_{args.lang}.zip"), "w",
                         zipfile.ZIP_DEFLATED) as z:
        z.write(csv_path, "prediction.csv")
    print(f"ensembled {len(args.runs)} runs -> {csv_path}")

    gold = None
    if args.gold_split:
        from huggingface_hub import hf_hub_download
        jl = hf_hub_download("QCRI/AynVQA-ArabicNLP26",
                             filename=f"task1b/{args.gold_split}_{args.lang}.jsonl", repo_type="dataset")
        gold_src = jl
    else:
        gold_src = args.gold
    if gold_src:
        gold = {str(r["id"]): r["labels"].index(True)
                for r in (json.loads(l) for l in open(gold_src, encoding="utf-8") if l.strip())}
        common = [i for i in order if i in gold]
        accsel = np.mean([picks[i] == gold[i] for i in common])
        print(f"selection accuracy = {accsel:.4f}  ->  CI ~= {1-accsel:.4f}  (n={len(common)})")


if __name__ == "__main__":
    main()
