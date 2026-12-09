# Skill Task #3 starter — Small-model sampling experiment (Qwen2.5-1.5B-Instruct)
# Task: systematically compare temperature / top-p combinations on fixed prompts
# and record how diversity, repetition, drift and factual errors change.
#
# Run (two installs — the PyTorch CPU index does not carry transformers,
# so do not put both packages on one --index-url line):
#   pip install transformers
#   pip install torch --index-url https://download.pytorch.org/whl/cpu
#       (on a machine with a GPU, install the CUDA torch build instead;
#        the script auto-detects cuda and uses bf16 there too)
#   python skill_task_3_sampling_starter.py            # full grid: 3 prompts x 12 combos
#   python skill_task_3_sampling_starter.py --quick    # smoke test: 1 prompt x 2 combos
#
# Outputs (written next to this script):
#   skill_task_3_results.md   — parameter x output comparison table
#   skill_task_3_results.csv  — same rows, machine-readable
#
# Notes for the write-up (the deliverable is YOUR 3 observations, not this script):
# - temperature 0.2 is near-greedy: expect near-identical outputs across top-p.
# - temperature 1.3 + top-p 1.0 is the wild corner: expect drift / repetition / errors.
# - Compare the SAME prompt across the grid first, then check whether the
#   pattern holds on a second prompt (task step 4) before concluding.
# - Generation is seeded per (prompt, temperature, top-p) so a rerun reproduces
#   the same table; change --seed to probe seed sensitivity if you want.
import argparse
import csv
import random
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"

TEMPERATURES = [0.2, 0.7, 1.0, 1.3]
TOP_PS = [0.5, 0.9, 1.0]

# 3 fixed prompts, one per type required by the task.
PROMPTS = {
    "A 开放问答": "用三句话解释什么是声调，并举一个普通话的例子。",
    "B 创意写作": "写一个故事开头：一位语言学家在深夜的实验室里，听到了一段奇怪的录音。",
    "C 事实问答": "北京话的儿化音有什么语音学特点？请简要回答。",
}

HERE = Path(__file__).resolve().parent


def build_messages(prompt: str):
    return [{"role": "user", "content": prompt}]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true",
                    help="smoke test: prompt A only, temp 0.2/1.0 x top-p 0.9")
    ap.add_argument("--max-new-tokens", type=int, default=120)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--out-prefix", default="skill_task_3_results")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16  # halves memory vs fp32; Qwen2.5 runs fine in bf16
    print(f"device={device} dtype=bf16 model={args.model}", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=dtype, device_map=device)
    model.eval()

    if args.quick:
        prompts = {"A 开放问答": PROMPTS["A 开放问答"]}
        grid = [(t, p) for t in (0.2, 1.0) for p in (0.9,)]
    else:
        prompts = PROMPTS
        grid = [(t, p) for t in TEMPERATURES for p in TOP_PS]

    rows = []
    for pname, prompt in prompts.items():
        messages = build_messages(prompt)
        text = tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)
        inputs = tok([text], return_tensors="pt").to(device)
        prompt_len = inputs["input_ids"].shape[1]
        for i, (temp, top_p) in enumerate(grid):
            # One seed per cell: same seed for every cell would conflate
            # seed effects with parameter effects, so seed by cell index.
            seed = args.seed + i
            random.seed(seed)
            torch.manual_seed(seed)
            with torch.no_grad():
                out = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=True,
                    temperature=temp,
                    top_p=top_p,
                    pad_token_id=tok.eos_token_id,
                )
            gen = tok.decode(out[0][prompt_len:], skip_special_tokens=True)
            gen = " ".join(gen.split())  # collapse newlines for the table
            rows.append({
                "prompt": pname,
                "temperature": temp,
                "top_p": top_p,
                "output": gen,
            })
            print(f"\n== {pname} | temp={temp} top_p={top_p} ==", flush=True)
            print(gen, flush=True)

    md_path = HERE / f"{args.out_prefix}.md"
    csv_path = HERE / f"{args.out_prefix}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["prompt", "temperature", "top_p", "output"])
        w.writeheader()
        w.writerows(rows)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# Skill Task #3 — temperature x top-p 对照表\n\n")
        f.write(f"模型：{args.model} · seed 基数 {args.seed} · "
                f"max_new_tokens={args.max_new_tokens} · device={device}\n\n")
        for pname, prompt in prompts.items():
            f.write(f"## {pname}\n\n> {prompt}\n\n")
            f.write("| temperature | top-p | 输出 |\n|---|---|---|\n")
            for r in rows:
                if r["prompt"] == pname:
                    out = r["output"].replace("|", "\\|")
                    f.write(f"| {r['temperature']} | {r['top_p']} | {out} |\n")
            f.write("\n")
    print(f"\nWrote {md_path} and {csv_path} ({len(rows)} rows)", flush=True)


if __name__ == "__main__":
    main()
