# Lesson 1.4 — Lab: Where Does the Time Go?

**Module 1: Inference Fundamentals and Metrics** · 13 minutes · CPU

---

## Introduction

Three lessons of theory. Now find out whether any of it is true on your machine.

By the end of this lab you will have proven, with your own measurements, that prompt length drives
TTFT and output length drives total time. You will have compared your measured decode speed
against the ceiling you calculated. And you will have started the results file that every
remaining module in this course adds to.

> **Before you start:** complete the setup guide — Python 3.10+, the virtual environment, and the
> Qwen2.5-1.5B-Instruct weights downloaded. If the model is not on disk yet, start that download
> now and read while it runs.

## The measurement discipline

One set of rules, used for the rest of the course:

**Warm up and discard.** The first run pays for lazy loading, cold file caches, and memory
allocation. Including it makes every later optimization look better than it is, because your
baseline absorbed the startup cost. Run once, throw the number away, then measure.

**Repeat at least three times.** One run measures one run. Report the median and look at the
spread. If your three runs vary by 20%, that variance is a finding — not something to hide by
reporting the best one.

**Record the conditions.** Model, precision, prompt length, output length, hardware. Always.

> A number without its conditions is not a measurement. It is a rumour.

## The measurement script

```python
"""Measure TTFT, TPOT, and throughput for a streamed generation."""

import time
from threading import Thread

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"

print("Loading model...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float16,
    device_map="cpu",
)
model.eval()


def measure(prompt_tokens: int, output_tokens: int) -> dict:
    """Run one generation and return its timing breakdown."""
    # Build a prompt of exactly the requested length.
    prompt = "the " * prompt_tokens
    inputs = tokenizer(prompt, return_tensors="pt")

    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True)
    kwargs = dict(
        **inputs,
        streamer=streamer,
        max_new_tokens=output_tokens,
        min_new_tokens=output_tokens,   # force a fixed output length
        do_sample=False,                # greedy: repeatable across runs
    )

    start = time.perf_counter()
    thread = Thread(target=model.generate, kwargs=kwargs)
    thread.start()

    ttft = None
    count = 0
    for _ in streamer:
        if ttft is None:
            ttft = time.perf_counter() - start   # first token ends prefill
        count += 1
    thread.join()

    total = time.perf_counter() - start
    decode_time = total - ttft

    # TPOT divides by tokens AFTER the first. The first token came from
    # prefill, not decode. Dividing by `count` here is the classic error.
    tpot = decode_time / max(count - 1, 1)

    return {
        "ttft": ttft,
        "tpot": tpot,
        "total": total,
        "tokens": count,
        "tok_per_sec": count / total,
    }


def run(prompt_tokens: int, output_tokens: int, repeats: int = 3) -> None:
    print(f"\nprompt={prompt_tokens} output={output_tokens}")

    measure(prompt_tokens, output_tokens)   # warmup, discarded
    print("  (warmup discarded)")

    results = [measure(prompt_tokens, output_tokens) for _ in range(repeats)]

    for i, r in enumerate(results, 1):
        print(f"  run {i}: TTFT {r['ttft']:.2f}s  "
              f"TPOT {r['tpot']:.4f}s  {r['tok_per_sec']:.1f} tok/s")

    rates = sorted(r["tok_per_sec"] for r in results)
    ttfts = sorted(r["ttft"] for r in results)
    print(f"  median: TTFT {ttfts[len(ttfts) // 2]:.2f}s  "
          f"{rates[len(rates) // 2]:.1f} tok/s")


if __name__ == "__main__":
    run(prompt_tokens=128, output_tokens=128)
```

Read it before running it. You extend this script in module 2, generalize it in module 5, and
point it at cloud endpoints in module 8 — it is worth understanding now rather than treating as a
black box you will later need to modify.

Three things to note:

- **`do_sample=False`** makes generation greedy and therefore repeatable. You are measuring speed,
  not creativity, and random sampling would add noise to every comparison
- **`min_new_tokens`** forces the exact output length you asked for, so your workload shape is
  what you think it is
- **The TPOT line** divides by `count - 1`. Read the comment

## Exercise 1 — Baseline

Run the script as written: 128-token prompt, 128-token output.

Record TTFT, TPOT, and tokens/sec.

This is the number every optimization for the next seven modules is measured against. Make it
honest — close other applications, plug the laptop in, and do not run it while something else is
compiling.

## Exercise 2 — Grow the prompt

Hold the output at 128 tokens. Run with prompt lengths of **128**, **512**, and **2,048**.

Chart TTFT and TPOT against prompt length.

**Expected finding:** TTFT rises roughly in proportion to prompt length. TPOT barely moves.

Write one sentence explaining why, then check it against lesson 1.1.

> **Slow machine?** The 2,048-token run may take a few minutes on CPU. Start it, then read
> exercise 3 while it works.

## Exercise 3 — Grow the output

Hold the prompt at 128 tokens. Run with output lengths of **32**, **128**, and **512**.

**Expected finding:** TTFT is flat across all three. Total time rises roughly linearly with output
length.

One sentence again.

Exercises 2 and 3 together are the empirical proof of lesson 1.1: one knob moves TTFT and leaves
the rest alone, the other moves total time and leaves TTFT alone. Two phases, independently
controllable.

> **If your numbers disagree with the expected shape**, that is a real finding worth chasing. The
> usual causes, in order of likelihood: you forgot the warmup; something else is using the CPU;
> the laptop is thermally throttling after several minutes of load; or you are swapping to disk
> because memory is tight. Check those before concluding the theory is wrong.

## Exercise 4 — Check your arithmetic

Two calculations against your own measurements.

**a) KV cache.** Using the lesson 1.2 formula, compute the KV cache size for your longest run
(2,048-token prompt + 128 output = 2,176 tokens, batch 1).

```
KV bytes per token = 2 × 28 × 2 × 128 × 2 = 28,672 bytes
2,176 tokens × 28,672 bytes ≈ 62 MB
```

Small, at batch 1 — exactly as lesson 1.2 predicted.

**b) The bandwidth ceiling.** Take the ceiling you calculated in lesson 1.2's practice. Compare it
against your measured tokens/sec from exercise 1.

```
ratio = measured tokens/sec ÷ calculated ceiling
```

Record the ratio.

> **How to read your ratio**
>
> - **0.3 to 0.9** — normal and healthy. You are memory-bandwidth-bound, as expected, and losing
>   the rest to imperfect memory utilization. Nothing is wrong
> - **Above 1.0** — your arithmetic is wrong, not your machine. Recheck the parameter count and
>   the precision. You cannot exceed a bandwidth ceiling
> - **Below 0.2** — something is misconfigured. Check for background load, thermal throttling,
>   or swapping
>
> **Below the ceiling is not failure.** The ceiling is a bound. Being at 60% of it means the
> theory works.

## Deliverable — start your results file

Create a file called `results.md` and keep it for the entire course.

```markdown
# Inference Results

**Machine:** [your CPU], [n] physical cores, [x] GB RAM, [y] GB/s memory bandwidth
**Model:** Qwen2.5-1.5B-Instruct
**Calculated FP16 decode ceiling:** [n] tokens/sec

| Variant | Hardware | Prompt | Output | TTFT (s) | TPOT (s) | tok/s | Notes |
|---------|----------|--------|--------|----------|----------|-------|-------|
| PyTorch FP16 | CPU | 128 | 128 | | | | module 1 baseline |
| PyTorch FP16 | CPU | 512 | 128 | | | | |
| PyTorch FP16 | CPU | 2048 | 128 | | | | |
| PyTorch FP16 | CPU | 128 | 512 | | | | |
```

> **⚠️ This file is a capstone deliverable**
>
> Every module from here adds rows. In module 8 you will assemble all of them into one comparison
> table and argue from it. Reconstructing missing measurements at that point means redoing labs —
> and, from module 6 onward, re-renting GPUs. Keep the file.

## Key takeaways

- **Warm up, repeat, record conditions** — every measurement, for the rest of this course
- Prompt length drives TTFT; output length drives total time. You proved both on your own hardware
- Your measured tokens/sec should sit below your calculated ceiling and within striking distance
  of it
- Above the ceiling means bad arithmetic; far below means a misconfiguration
- `results.md` is the reference point for all seven remaining modules

## What's next

You now know exactly how slow this model is on your laptop — and, more usefully, why. It is
memory-bandwidth-bound, and you have the number to prove it.

The first fix is not a bigger machine. It is getting the model out of the research framework that
trained it and into a runtime built to execute it. That is module 2, and it is the only thing that
changes.
