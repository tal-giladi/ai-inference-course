#!/usr/bin/env python3
"""Score a model against the Module 4 quality evaluation set.

Usage:
    python score_eval.py --model qwen-f16.gguf  --out eval-fp16.json
    python score_eval.py --model qwen-q8.gguf   --out eval-int8.json
    python score_eval.py --model qwen-q4.gguf   --out eval-int4.json
    python score_eval.py --report eval-fp16.json eval-int8.json eval-int4.json

The point of this script is not the scoring code. It is that the same 30 prompts,
scored the same way, are run against every variant -- so the comparison is fair.
Module 5's benchmark discipline applied to quality rather than speed.
"""

import argparse
import json
import re
import sys
from pathlib import Path

PROMPTS = Path(__file__).with_name("eval-prompts.json")


# --------------------------------------------------------------------------
# Scoring rules
#
# Each returns True (correct) or False. Kept deliberately simple: a rule you
# cannot apply consistently by hand is a rule you cannot trust.
# --------------------------------------------------------------------------

def _final_number(text):
    """Last number in the output. Models often show working before answering."""
    matches = re.findall(r"-?\d+(?:\.\d+)?", text.replace(",", ""))
    return matches[-1] if matches else None


def score(rule, output, expected):
    text = output.strip()

    if rule == "contains":
        return str(expected) in text

    if rule == "contains_ci":
        return str(expected).lower() in text.lower()

    if rule == "exact_stripped":
        return text == str(expected)

    if rule == "word_count":
        return len(text.split()) == expected

    if rule == "line_count":
        return len([ln for ln in text.splitlines() if ln.strip()]) == expected

    if rule == "sentence_count":
        return len([s for s in re.split(r"[.!?]+", text) if s.strip()]) == expected

    if rule == "final_number":
        got = _final_number(text)
        if got is None:
            return False
        try:
            return abs(float(got) - float(expected)) < 0.01
        except ValueError:
            return False

    if rule == "json_keys":
        try:
            parsed = json.loads(text)
        except (json.JSONDecodeError, TypeError):
            return False
        return isinstance(parsed, dict) and set(parsed.keys()) == set(expected.keys())

    if rule == "json_exact":
        try:
            return json.loads(text) == expected
        except (json.JSONDecodeError, TypeError):
            return False

    raise ValueError(f"unknown scoring rule: {rule}")


# --------------------------------------------------------------------------
# Running
# --------------------------------------------------------------------------

def generate(model_path, prompt):
    """Replace with the call for your runtime.

    Keep generation GREEDY and the max token count FIXED across every variant.
    Sampling would add randomness to a comparison that is trying to isolate the
    effect of quantization.
    """
    raise NotImplementedError(
        "Wire this to your runtime (llama-cpp-python, transformers, or an HTTP\n"
        "endpoint). Use do_sample=False / temperature=0 and the same max_tokens\n"
        "for every variant, or the comparison is not measuring what you think."
    )


def run(model_path, out_path):
    spec = json.loads(PROMPTS.read_text(encoding="utf-8"))
    results = []

    for item in spec["prompts"]:
        output = generate(model_path, item["prompt"])
        correct = score(item["scoring"], output, item["expected"])
        results.append({
            "id": item["id"],
            "category": item["category"],
            "correct": correct,
            "output": output.strip()[:200],   # truncated: for eyeballing failures
        })
        print(f"  {item['id']}  {'PASS' if correct else 'FAIL'}")

    payload = {"model": str(model_path), "results": results}
    Path(out_path).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    summarise(payload)
    return payload


def summarise(payload):
    cats = {}
    for r in payload["results"]:
        hit, total = cats.get(r["category"], (0, 0))
        cats[r["category"]] = (hit + int(r["correct"]), total + 1)

    print(f"\n{payload['model']}")
    for cat in ("factual", "instruction", "reasoning"):
        if cat in cats:
            hit, total = cats[cat]
            print(f"  {cat:<12} {hit}/{total}")
    total_hit = sum(h for h, _ in cats.values())
    total_all = sum(t for _, t in cats.values())
    print(f"  {'TOTAL':<12} {total_hit}/{total_all}")


def report(paths):
    """Print the comparison table for the module 4 lab."""
    payloads = [json.loads(Path(p).read_text(encoding="utf-8")) for p in paths]

    print("| Variant | Factual /10 | Instruction /10 | Reasoning /10 | Total /30 |")
    print("|---------|-------------|-----------------|---------------|-----------|")

    for payload in payloads:
        cats = {}
        for r in payload["results"]:
            hit, total = cats.get(r["category"], (0, 0))
            cats[r["category"]] = (hit + int(r["correct"]), total + 1)
        f = cats.get("factual", (0, 0))[0]
        i = cats.get("instruction", (0, 0))[0]
        rr = cats.get("reasoning", (0, 0))[0]
        name = Path(payload["model"]).stem
        print(f"| {name} | {f} | {i} | {rr} | {f + i + rr} |")

    print("\nExpected shape: factual holds, instruction slips, reasoning drops most.")
    print("If your reasoning scores do NOT drop, that is a legitimate result worth")
    print("reporting -- ten prompts is a small sample. Note it and move on.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", help="path to the model variant to evaluate")
    parser.add_argument("--out", help="where to write the per-prompt results")
    parser.add_argument("--report", nargs="+", help="result files to tabulate")
    args = parser.parse_args()

    if args.report:
        report(args.report)
    elif args.model and args.out:
        run(args.model, args.out)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
