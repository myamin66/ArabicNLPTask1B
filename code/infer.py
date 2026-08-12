"""ImageEval 2026 Task 1b — zero-shot / adapter inference with EXACTLY-ONE-TRUE
selection.

For each item (image + 3 statements) we score every statement's "grounded"
probability with a Qwen2.5-VL model (logit of the answer being True minus False),
then mark the single highest-scoring statement `true` and the other two `false`.
Because exactly one statement is grounded, this makes the official metric
CI = 1 - (accuracy of picking the grounded one), and CFHR = 0.

Examples
  # score locally on labelled dev (prints CI / accuracy)
  python infer.py --lang en --split dev  --model Qwen/Qwen2.5-VL-7B-Instruct --out ../runs/dev_en_7b
  # blind test -> submission
  python infer.py --lang en --split test --model Qwen/Qwen2.5-VL-7B-Instruct --out ../runs/test_en_7b
  # 32B on one 80GB GPU
  python infer.py --lang msa --split test --model Qwen/Qwen2.5-VL-32B-Instruct --load-in-4bit --out ../runs/test_msa_32b
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

REPO_ID = "QCRI/AynVQA-ArabicNLP26"

# Per-statement grounding prompt (same spirit as the official baseline).
PROMPT = (
    "You are checking a statement against an image for visual hallucination. "
    "Look only at what the image actually shows.\n\n"
    "Statement: \"{s}\"\n\n"
    "If the image clearly supports the statement, answer True. If the statement "
    "describes something not in the image or contradicted by it, answer False. "
    "Answer with only one word: True or False."
)


def load_records(task, split, lang, max_items=None):
    from huggingface_hub import hf_hub_download
    jsonl = hf_hub_download(REPO_ID, filename=f"{task}/{split}_{lang}.jsonl", repo_type="dataset")
    records = [json.loads(l) for l in open(jsonl, encoding="utf-8") if l.strip()]
    if max_items:
        records = records[:max_items]
    # fetch all images in parallel; map relative path -> local path
    needed = sorted({r["image"] for r in records})

    def fetch(rel):
        return hf_hub_download(REPO_ID, filename=rel, repo_type="dataset")

    paths = {}
    with ThreadPoolExecutor(max_workers=16) as ex:
        for rel, p in zip(needed, ex.map(fetch, needed)):
            paths[rel] = p
    return records, paths


JOINT_PROMPT = (
    "Look carefully at the image. Exactly one of the following statements is grounded "
    "in the image; the other two are not supported by it.\n"
    "0) {s0}\n1) {s1}\n2) {s2}\n"
    "Which statement is grounded in the image? Answer with only the number 0, 1, or 2."
)


def digit_token_ids(processor):
    tok = processor.tokenizer
    out = []
    for d in ["0", "1", "2"]:
        ids = set()
        for w in [d, " " + d]:
            t = tok(w, add_special_tokens=False).input_ids
            if t:
                ids.add(t[0])
        out.append(sorted(ids))
    return out  # [[ids for 0], [ids for 1], [ids for 2]]


@torch.no_grad()
def joint_scores(model, processor, image_path, statements, digit_ids, proc_vision):
    """Show all 3 statements, read the first-token logits over {0,1,2} as scores."""
    conv = [{"role": "user", "content": [
        {"type": "image", "image": image_path},
        {"type": "text", "text": JOINT_PROMPT.format(s0=statements[0], s1=statements[1], s2=statements[2])}]}]
    prompt = processor.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = proc_vision(conv)
    inputs = processor(text=[prompt], images=image_inputs, videos=video_inputs,
                       padding=True, return_tensors="pt").to(model.device)
    logits = model(**inputs).logits[0, -1].float()
    scores = [float(torch.logsumexp(logits[ids], 0)) for ids in digit_ids]
    del inputs, logits
    torch.cuda.empty_cache()
    return scores


def tf_token_ids(processor):
    tok = processor.tokenizer
    def ids(words):
        out = set()
        for w in words:
            t = tok(w, add_special_tokens=False).input_ids
            if t:
                out.add(t[0])
        return sorted(out)
    trues = ids(["True", " True", "true", " true", "TRUE"])
    falses = ids(["False", " False", "false", " false", "FALSE"])
    return trues, falses


@torch.no_grad()
def grounded_scores(model, processor, image_path, statements, true_ids, false_ids, proc_vision):
    """Return a grounded-ness score per statement (higher = more grounded)."""
    scores = []
    for s in statements:
        conv = [{"role": "user", "content": [
            {"type": "image", "image": image_path},
            {"type": "text", "text": PROMPT.format(s=s)}]}]
        prompt = processor.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = proc_vision(conv)
        inputs = processor(text=[prompt], images=image_inputs, videos=video_inputs,
                           padding=True, return_tensors="pt").to(model.device)
        logits = model(**inputs).logits[0, -1].float()  # next-token distribution
        t = torch.logsumexp(logits[true_ids], 0)
        f = torch.logsumexp(logits[false_ids], 0)
        scores.append(float(t - f))
        del inputs, logits
        torch.cuda.empty_cache()
    return scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", required=True, choices=["en", "msa"])
    ap.add_argument("--split", required=True, choices=["train", "dev", "devtest", "test"])
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    ap.add_argument("--out", required=True, help="output dir (writes prediction.csv, scores.npy)")
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--max-pixels", type=int, default=512 * 28 * 28)
    ap.add_argument("--max-items", type=int, default=None)
    ap.add_argument("--task", default="task1b")
    ap.add_argument("--method", default="perstatement", choices=["perstatement", "joint"])
    ap.add_argument("--adapter", default=None, help="path to a LoRA adapter (fine-tuned model)")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
    from qwen_vl_utils import process_vision_info

    records, paths = load_records(args.task, args.split, args.lang, args.max_items)
    labelled = "labels" in records[0]
    print(f"{len(records)} items | labelled={labelled} | model={args.model} 4bit={args.load_in_4bit}")

    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    load_kwargs = dict(torch_dtype=dtype, device_map="auto")
    if args.load_in_4bit:
        from transformers import BitsAndBytesConfig
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype, bnb_4bit_use_double_quant=True)
    processor = AutoProcessor.from_pretrained(args.model, max_pixels=args.max_pixels)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(args.model, **load_kwargs).eval()
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter).eval()
        print(f"loaded LoRA adapter: {args.adapter}")
    true_ids, false_ids = tf_token_ids(processor)
    digit_ids = digit_token_ids(processor)
    print(f"method={args.method}")

    from tqdm.auto import tqdm
    all_scores = []          # (n_items, 3)
    rows = []                # (id, statement_index, prediction)
    for r in tqdm(records, desc="infer"):
        if args.method == "joint":
            sc = joint_scores(model, processor, paths[r["image"]], r["statements"],
                              digit_ids, process_vision_info)
        else:
            sc = grounded_scores(model, processor, paths[r["image"]], r["statements"],
                                 true_ids, false_ids, process_vision_info)
        all_scores.append(sc)
        pick = int(np.argmax(sc))    # exactly one true
        for si in range(3):
            rows.append((r["id"], si, "true" if si == pick else "false"))

    all_scores = np.array(all_scores, dtype=np.float32)
    np.save(os.path.join(args.out, "scores.npy"), all_scores)
    np.save(os.path.join(args.out, "ids.npy"), np.array([r["id"] for r in records], dtype=object))
    csv_path = os.path.join(args.out, "prediction.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["id", "statement_index", "prediction"]); w.writerows(rows)
    with zipfile.ZipFile(os.path.join(args.out, f"prediction_{args.lang}.zip"), "w",
                         zipfile.ZIP_DEFLATED) as z:
        z.write(csv_path, "prediction.csv")
    print(f"wrote {csv_path} and prediction_{args.lang}.zip")

    if labelled:  # local accuracy = 1 - CI
        gold = [r["labels"].index(True) for r in records]
        pred = [int(np.argmax(s)) for s in all_scores]
        acc = np.mean([g == p for g, p in zip(gold, pred)])
        print(f"selection accuracy = {acc:.4f}  ->  CI ~= {1-acc:.4f}  (combined_accuracy = {acc:.4f})")
        print("For the official numbers run:  python <repo>/task1/scorer/score.py "
              f"--task 1b --gold <repo>/task1/data/task1b/{args.split}_{args.lang}.jsonl --pred {csv_path}")


if __name__ == "__main__":
    main()
