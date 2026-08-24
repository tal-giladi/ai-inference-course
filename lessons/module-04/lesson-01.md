# Lesson 4.1 — Why Smaller Weights Run Faster

**Module 4: Quantization** · 12 minutes · CPU

---

## Introduction

Modules 2 and 3 made better use of the bytes being moved. This module removes bytes.

It is the single largest lever in the course — a four-fold reduction in model size is routine —
and it is the only one that can damage your model's output. So the module has two jobs, and the
second one matters more: shrink the model, then **prove what the shrinking cost**.

This lesson is about why it works, because understanding the mechanism tells you exactly when it
will help and when it will not.

## It all comes from one formula

Module 1, lesson 1.2:

> **📐 Formula**
>
> `decode ceiling (tokens/sec) ≈ memory bandwidth ÷ weight bytes`

Weight bytes is in the **denominator**. Halve it, and the ceiling doubles.

That is the entire mechanism. State it plainly before any format detail:

> **Quantization speeds up decode primarily because there is less to read — not because the
> arithmetic is faster.**

This surprises people. The intuition is that integer math is quicker than floating-point math, so
smaller numbers must compute faster. On modern hardware that is a secondary effect at best, and on
some hardware INT4 weights are converted back to a floating-point format *before* being multiplied
— which means the arithmetic is arguably doing more work, not less.

The win is still real and still large. The expensive part was never the multiply. It was the trip
from memory.

## Which is why it helps decode, not prefill

Here is the consequence that separates people who understand this from people who apply it
blindly.

**Decode is memory-bandwidth-bound.** It reads every weight to produce one token, so fewer bytes
means directly faster. Quantization helps enormously.

**Prefill is compute-bound.** It does plenty of arithmetic per byte loaded — the processor is
genuinely busy, not waiting. Loading fewer bytes does not unblock anything that was blocked.
Quantization helps much less.

> **⚠️ Common mistake: optimizing the wrong bottleneck**
>
> Someone running a classification workload — 2,000 tokens in, one token out — quantizes to INT4,
> measures, and finds almost no speedup. They conclude quantization does not work, or that they
> did it wrong.
>
> Neither. They optimized a phase that was not the bottleneck. That workload is essentially all
> prefill, and prefill is not bandwidth-limited.
>
> **Check which phase dominates before you expect a win.** Module 1, lesson 1.1 taught you how.

## The numbers for our model

Extend the table you already have. At 50 GB/s of memory bandwidth:

| Format | Bytes/param | Weights | Ceiling |
|---|---|---|---|
| FP16 | 2 | 3.08 GB | ~16 tok/s |
| INT8 | 1 | 1.54 GB | ~32 tok/s |
| INT4 | 0.5 | 0.77 GB | ~65 tok/s |

Four times smaller, four times the ceiling. Then the honesty caveat, which belongs in the lesson
and not in a footnote:

> **⚠️ Real INT4 models do not hit 4×**
>
> Three reasons:
>
> 1. Quantized formats store **scale and zero-point metadata** alongside the small integers. That
>    metadata is real bytes and it is not free
> 2. Some layers are commonly left at **higher precision** because they are small and
>    disproportionately sensitive
> 3. **Dequantization costs something** — unpacking 4-bit values into something the arithmetic
>    units can use takes work
>
> A realistic expectation from INT4 is **2.5× to 3.5×**, not 4×.
>
> If you were promised 4× and measure 3×, you will think you failed. You did not. If you were told
> 2.5–3.5× and measure 3×, you have confirmed the theory.

## The other two wins

Speed is the headline. Two more benefits matter operationally.

**The model fits on cheaper hardware.** A 7B model in FP16 needs 14 GB of weights and will not fit
a 16 GB GPU with room to serve anyone. In INT4 it needs 3.5 GB and fits comfortably. That is a
different price tier of machine.

**Freed memory becomes KV cache, which becomes concurrency.** This is the one people forget, and
module 3 explains why it matters.

On a 16 GB GPU serving our model:

```
FP16:  16 − 3.08 = 12.92 GB free  →  12.92e9 ÷ 28,672 ≈ 450,000 tokens of cache
INT4:  16 − 0.77 = 15.23 GB free  →  15.23e9 ÷ 28,672 ≈ 531,000 tokens of cache
```

About 81,000 extra tokens of cache — roughly 200 more concurrent 400-token conversations, bought
alongside the speedup rather than instead of it.

And it becomes a third thing in module 7: a 0.77 GB model **loads far faster** than a 3.08 GB one,
which cuts cold-start time, which cuts cost on scale-to-zero deployments. One technique, three
payoffs, in three different modules.

## Practice

### 1. Recompute your own ceilings

Using your machine's memory bandwidth from module 1, calculate your predicted **INT8** and
**INT4** ceilings for Qwen2.5-1.5B.

Write both down. Lesson 4.4 measures against them.

### 2. The prefill question

You run a document classification service: **2,000-token inputs, one-token outputs**. You quantize
to INT4. Estimate the speedup.

<details>
<summary>Answer</summary>

**Small — likely well under 1.5×.**

The workload is essentially all prefill, which is compute-bound. The bandwidth effect that drives
quantization's speedup has almost nothing to act on, because there is only one decode step.

You will still gain something: a smaller memory footprint means better batching and more
concurrent documents in flight, and the single prefill pass does read the weights once. But the
dramatic decode speedup simply does not apply to a workload with no meaningful decode phase.

**This is the most valuable question in the lesson.** If you can answer it, you will not waste a
week quantizing a service that needed a faster processor.
</details>

### 3. The concurrency question

Quantizing your model frees **2 GB** of VRAM. At 28 KB per token and an average conversation of
400 tokens, how many more concurrent conversations can you serve?

<details>
<summary>Answer</summary>

```
2e9 bytes ÷ 28,672 bytes/token ≈ 69,700 additional tokens of cache
69,700 ÷ 400 tokens per conversation ≈ 174 more concurrent conversations
```

On a machine that might previously have served a few hundred, that is a substantial capacity
increase — obtained without renting anything.
</details>

## Key takeaways

- Decode is memory-bandwidth-bound; **smaller weights raise the ceiling proportionally**
- The speedup comes from moving fewer bytes, **not** from faster arithmetic
- **Prefill-heavy workloads benefit much less** — identify your dominant phase first
- Expect **2.5–3.5× from INT4**, not the theoretical 4×, because of metadata, sensitive layers
  kept at higher precision, and dequantization cost
- Freed memory becomes KV cache, which becomes concurrency
- Smaller models also load faster, which becomes money in module 7

## What's next

"Smaller" is not one thing. There are several ways to spend fewer bits, they differ in more than
size, and choosing one requires knowing what your hardware can actually execute natively.
