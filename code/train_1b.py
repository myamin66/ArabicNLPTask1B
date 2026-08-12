"""LoRA fine-tune Qwen2.5-VL for Task 1b as SELECTION: given the image + all three
statements (the JOINT prompt from infer.py), output the grounded index 0/1/2.
Consistent with `infer.py --method joint --adapter <out>/best`.

Reuses the SHROOM VLM fixes (use_reentrant=False, enable_input_require_grads).

  python train_1b.py --langs en msa --out ../runs/ft_7b_joint \
    --model Qwen/Qwen2.5-VL-7B-Instruct --epochs 3 --grad-accum 8 --lr 1e-4 --bf16
Then validate:
  python infer.py --lang en --split dev --model Qwen/Qwen2.5-VL-7B-Instruct \
    --method joint --adapter ../runs/ft_7b_joint/best --out ../runs/dev_en_ft
"""
from __future__ import annotations

import argparse
import os
import random
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from infer import JOINT_PROMPT, digit_token_ids, joint_scores, load_records

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def build_example(processor, proc_vision, image_path, statements, target_idx):
    """Return (inputs dict, labels) for one item; loss only on the target digit."""
    conv = [{"role": "user", "content": [
        {"type": "image", "image": image_path},
        {"type": "text", "text": JOINT_PROMPT.format(s0=statements[0], s1=statements[1], s2=statements[2])}]}]
    prompt = processor.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)
    full = prompt + str(target_idx)
    image_inputs, video_inputs = proc_vision(conv)
    enc_full = processor(text=[full], images=image_inputs, videos=video_inputs, return_tensors="pt")
    enc_prompt = processor(text=[prompt], images=image_inputs, videos=video_inputs, return_tensors="pt")
    lp = enc_prompt["input_ids"].shape[1]
    labels = enc_full["input_ids"].clone()
    labels[:, :lp] = -100
    return enc_full, labels


@torch.no_grad()
def eval_dev(model, processor, proc_vision, lang, digit_ids, split="dev", max_items=None):
    recs, paths = load_records("task1b", split, lang, max_items)
    model.eval()
    correct = 0
    for r in recs:
        sc = joint_scores(model, processor, paths[r["image"]], r["statements"], digit_ids, proc_vision)
        if int(np.argmax(sc)) == r["labels"].index(True):
            correct += 1
    return correct / len(recs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--langs", nargs="+", default=["en", "msa"])
    ap.add_argument("--train-splits", nargs="+", default=["train"],
                    help="splits pooled for training, e.g. train dev")
    ap.add_argument("--eval-split", default="dev", help="split for per-epoch eval (devtest now labelled)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--max-pixels", type=int, default=512 * 28 * 28)
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--eval-max", type=int, default=None, help="cap dev items during eval (speed)")
    args = ap.parse_args()

    set_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    device = torch.device("cuda")
    from transformers import (Qwen2_5_VLForConditionalGeneration, AutoProcessor,
                              get_linear_schedule_with_warmup)
    from qwen_vl_utils import process_vision_info
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    # training examples: (image_path, statements, target_idx), pooled over languages
    examples = []
    for lang in args.langs:
        for split in args.train_splits:
            recs, paths = load_records("task1b", split, lang)
            for r in recs:
                examples.append((paths[r["image"]], r["statements"], r["labels"].index(True)))
    random.shuffle(examples)
    print(f"train examples={len(examples)} langs={args.langs} splits={args.train_splits}")

    dtype = torch.bfloat16 if args.bf16 else torch.float32
    load_kwargs = dict(torch_dtype=dtype, device_map={"": 0})
    if args.load_in_4bit:
        from transformers import BitsAndBytesConfig
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype, bnb_4bit_use_double_quant=True)
    processor = AutoProcessor.from_pretrained(args.model, max_pixels=args.max_pixels)
    base = Qwen2_5_VLForConditionalGeneration.from_pretrained(args.model, **load_kwargs)
    if args.load_in_4bit:
        base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True)
    lora = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.05,
                      bias="none", target_modules=LORA_TARGETS, task_type="CAUSAL_LM")
    model = get_peft_model(base, lora)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    digit_ids = digit_token_ids(processor)

    params = [p for p in model.parameters() if p.requires_grad]
    print(f"trainable params: {sum(p.numel() for p in params)/1e6:.1f}M")
    optim = torch.optim.AdamW(params, lr=args.lr)
    total = (len(examples) // args.grad_accum) * args.epochs
    sched = get_linear_schedule_with_warmup(optim, int(total * 0.03), max(total, 1))

    best = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train(); t0 = time.time(); running = 0.0; nb = 0; optim.zero_grad()
        random.shuffle(examples)
        for step, (img, stmts, tgt) in enumerate(examples):
            try:
                enc, labels = build_example(processor, process_vision_info, img, stmts, tgt)
            except Exception as e:
                continue
            enc = {k: v.to(device) for k, v in enc.items()}
            labels = labels.to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.bf16):
                loss = model(**enc, labels=labels).loss / args.grad_accum
            loss.backward(); running += loss.item() * args.grad_accum; nb += 1
            if (step + 1) % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                optim.step(); sched.step(); optim.zero_grad()
            if step % 200 == 0:
                print(f"  ep{epoch} step {step}/{len(examples)} loss={running/max(nb,1):.4f}", flush=True)

        accs = {lg: eval_dev(model, processor, process_vision_info, lg, digit_ids,
                             args.eval_split, args.eval_max)
                for lg in args.langs}
        mean_acc = float(np.mean(list(accs.values())))
        print(f"[epoch {epoch}] loss={running/max(nb,1):.4f} dev_acc={accs} mean={mean_acc:.4f} "
              f"CI~={1-mean_acc:.4f} time={time.time()-t0:.0f}s", flush=True)
        if mean_acc > best:
            best = mean_acc
            save_dir = os.path.join(args.out, "best")
            model.save_pretrained(save_dir)
            processor.save_pretrained(save_dir)
            print(f"    saved best adapter (mean dev acc {best:.4f}) -> {save_dir}")
    print(f"DONE. best mean dev acc = {best:.4f} (CI ~= {1-best:.4f})")


if __name__ == "__main__":
    main()
