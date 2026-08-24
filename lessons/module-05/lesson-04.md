# Lesson 5.4 — Lab: The Comparison Table

**Module 5: Benchmarking and Performance Tuning** · 12 minutes · CPU

---

## Introduction

You are building the benchmark harness you will use for the rest of the course — including against
paid endpoints in module 7 and a production deployment in module 8.

Its output is a capstone deliverable. Build it properly.

## The harness

The design requirement that matters: **the same code must measure a local model and a remote HTTP
endpoint.** Module 8 compares a laptop against a cloud deployment directly, and that comparison is
only valid if both numbers came from identical measurement code.

```python
"""Reusable inference benchmark. Works against local models and HTTP endpoints."""

import argparse
import json
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, asdict


@dataclass
class Conditions:
    """Recorded alongside every result. A number without these is unusable."""
    target: str
    hardware: str
    prompt_tokens: int
    output_tokens: int
    concurrency: int
    warmup_runs: int
    measured_runs: int


def percentile(values, p):
    ordered = sorted(values)
    index = min(int(len(ordered) * p / 100), len(ordered) - 1)
    return ordered[index]


def benchmark(client, conditions: Conditions) -> dict:
    """Run warmup, then measured requests, and summarise."""
    prompt = "the " * conditions.prompt_tokens

    for _ in range(conditions.warmup_runs):
        client.generate(prompt, conditions.output_tokens)

    results = []

    def one_request():
        start = time.perf_counter()
        ttft, tokens = client.generate(prompt, conditions.output_tokens)
        total = time.perf_counter() - start
        return {
            "ttft": ttft,
            "tpot": (total - ttft) / max(tokens - 1, 1),   # tokens AFTER the first
            "total": total,
            "tokens": tokens,
        }

    wall_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=conditions.concurrency) as pool:
        futures = [pool.submit(one_request)
                   for _ in range(conditions.measured_runs)]
        results = [f.result() for f in futures]
    wall_total = time.perf_counter() - wall_start

    latencies = [r["total"] for r in results]
    total_tokens = sum(r["tokens"] for r in results)

    return {
        "conditions": asdict(conditions),
        "ttft_p50": percentile([r["ttft"] for r in results], 50),
        "ttft_p99": percentile([r["ttft"] for r in results], 99),
        "tpot_p50": percentile([r["tpot"] for r in results], 50),
        "p50": percentile(latencies, 50),
        "p90": percentile(latencies, 90),
        "p99": percentile(latencies, 99),
        "throughput": total_tokens / wall_total,      # aggregate, all requests
        "spread": max(latencies) - min(latencies),
    }


def as_markdown_row(result: dict, label: str) -> str:
    c = result["conditions"]
    return (f"| {label} | {c['hardware']} | {c['prompt_tokens']} | "
            f"{c['output_tokens']} | {c['concurrency']} | "
            f"{result['ttft_p50']:.2f} | {result['tpot_p50']:.4f} | "
            f"{result['throughput']:.1f} | {result['p99']:.2f} |")
```

Two design decisions worth noticing:

**Conditions are a required argument, not an optional annotation.** You cannot produce a number
without recording what produced it. The harness makes the right thing the easy thing.

**Throughput is aggregate across all requests over wall-clock time.** That is the operator's
metric from module 1. State this convention when you report, because the alternative — per-request
token rate — is a different number.

Two client adapters, sharing the same interface:

```python
class LocalClient:
    """Wraps a local model."""
    def generate(self, prompt, max_tokens) -> tuple[float, int]:
        ...   # returns (ttft_seconds, tokens_generated)


class HTTPClient:
    """Wraps any OpenAI-compatible endpoint — vLLM, HF, RunPod, SageMaker."""
    def __init__(self, base_url, api_key="not-needed"):
        ...
    def generate(self, prompt, max_tokens) -> tuple[float, int]:
        ...   # streams, times the first chunk
```

The `HTTPClient` is what makes modules 7 and 8 possible. Because vLLM speaks the OpenAI protocol
(module 3), one adapter covers every remote deployment in the rest of the course.

## Exercise 1 — Two shapes, all variants

Run the harness across every variant you have built:

- PyTorch FP16
- ONNX FP16 (tuned)
- vLLM (Docker CPU, float32 — see the note below)
- INT8 GGUF
- INT4 GGUF

Under both shapes:

- **Summarization:** 2,000-token prompt, 100-token output
- **Chat:** 30-token prompt, 500-token output

Ten cells. Produce one table.

> **⚠️ Label the vLLM row carefully.** The module 3 CPU container runs `--dtype float32`, because CPU
> FP16 support is limited. That row is **not** directly comparable to your FP16 PyTorch baseline —
> it is a different precision. Note it in the table rather than quietly ranking them against each
> other, which is exactly the unstated-conditions error lesson 5.1 warns about.
>
> Your Colab T4 numbers from module 3 are FP16 and comparable, but on different hardware. Keep the
> hardware column populated.

> **What you are looking for**
>
> **The ranking is not the same between the two shapes.**
>
> Quantization's advantage is much larger on the chat shape, because chat is decode-dominated and
> quantization is a bandwidth fix (module 4, lesson 4.1). On the summarization shape — mostly
> prefill, which is compute-bound — the variants cluster much more closely together.
>
> **A student who reports one ranking has missed the point of the exercise.** State which variant
> wins each shape, and explain the difference.

> **Runtime warning:** the 2,000-token prompt cells are slow on CPU. Budget time, or run the
> summarization shape for three variants rather than five — the interesting finding lives in the
> chat column.

## Exercise 2 — Saturation curve

Take your best variant. Sweep concurrency at **1, 5, 10, 25, 50** against the vLLM server.

Plot throughput and p99 latency together on dual y-axes. **Mark the knee.** Record the concurrency
it sits at.

Compare this to the knee you found in module 3's lab. If quantization moved it, explain why.

<details>
<summary>What to expect</summary>

The knee usually moves **right** after quantization — smaller weights mean more memory free for KV
cache, which means the scheduler can admit more sequences before hitting the capacity wall. You
can sustain more concurrency before latency turns up.

That is module 3's lesson and module 4's lesson interacting, which is exactly the kind of thing a
comparison table makes visible and a single measurement does not.
</details>

## Exercise 3 — Diagnose your own machine

Using lesson 5.3's table and your own measurements, answer:

**Which resource limits your deployment?**

Cite the specific numbers that support it:

- Measured tokens/sec against your calculated ceiling
- Queue depth at your operating point
- KV cache utilization
- Core utilization during prefill and during decode

Then name **the one change you would make next**, and predict its effect in a sentence.

Being able to say "nothing is wrong, this is at 80% of its physical limit" is a valid and valuable
answer.

## Exercise 4 — Write it up

Produce a benchmark report with the full header from lesson 5.1:

```markdown
# Inference Benchmark Report

**Model:** Qwen2.5-1.5B-Instruct
**Hardware:** [processor], [n] physical cores, [x] GB [memory type]
**Memory bandwidth:** [y] GB/s (calculated FP16 ceiling: [z] tok/s)
**Method:** 3 warmup runs discarded, [n] measured runs, greedy decoding
**Date:** [date]

## Chat shape — 30-token prompt, 500-token output, concurrency 1

| Variant | TTFT p50 | TPOT p50 | tok/s | p99 | Spread |
|---------|----------|----------|-------|-----|--------|

## Summarization shape — 2,000-token prompt, 100-token output, concurrency 1

| Variant | TTFT p50 | TPOT p50 | tok/s | p99 | Spread |
|---------|----------|----------|-------|-----|--------|

## Saturation — best variant, chat shape

| Concurrency | Throughput | p50 | p99 | Queue depth |
|-------------|------------|-----|-----|-------------|

**Knee:** concurrency [n]

## Bottleneck diagnosis

[Which resource, the numbers supporting it, and the next change you would make]
```

Write it for **someone who was not present and is inclined to doubt you.** That is the standard
from lesson 5.1, and this report is where you meet it.

> **This report is a capstone deliverable** and the reference point for every remote deployment in
> modules 6, 7, and 8. Every cloud endpoint you measure gets compared against these rows.

## Key takeaways

- One harness, two workload shapes, every variant — **measured identically**
- The same code measures a local model and a remote endpoint, which is what makes module 8's
  comparison valid
- **The ranking changed between shapes**, and you can explain why
- You have a saturation curve with a marked knee for your own hardware
- You have a written bottleneck diagnosis supported by numbers
- Everything deployed in Part Two gets measured with this same harness

## What's next

Part One is complete. You know how inference works, you have made it substantially faster, and you
can prove every claim you would make about it.

It runs on your laptop and nowhere else. Part Two fixes that — starting with the container, and
starting to cost money.
