# Lesson 1.2 — The Memory Bill

**Module 1: Inference Fundamentals and Metrics** · 12 minutes · CPU

---

## Introduction

"Will this model fit?" is the question that decides what hardware you rent, which is to say it
decides what you spend. Most people answer it by trying and seeing whether it crashes.

You can do better than that. Everything you need to answer it precisely is in a small text file
that ships with every model, plus arithmetic you can do on a napkin. By the end of this lesson you
will be able to look at a model, a batch size, and a context length, and say whether it fits in
16 GB — before renting anything.

You will also learn the single most useful idea in this module: why a faster processor often makes
no difference at all, and what actually sets the speed limit.

## Two things consume memory

**Weights** are the model's parameters. Fixed size, known before you start:

> **📐 Formula**
>
> `weight bytes = parameter count × bytes per parameter`

Bytes per parameter depends on the number format:

| Format | Bytes per parameter |
|---|---|
| FP32 | 4 |
| FP16 / BF16 | 2 |
| FP8 / INT8 | 1 |
| INT4 | 0.5 |

That table is a preview of module 4, where you will halve this number twice. For now, note that
weights are the *predictable* part of the memory bill.

**The KV cache** is the part that surprises people.

> During decode, the model would otherwise re-read the entire conversation from scratch for every
> new token. Instead it keeps the intermediate results for tokens it has already processed — the
> **keys** and **values** — and reuses them. That store is the **KV cache**. It trades memory for
> a very large amount of repeated work.

It is an excellent trade. It is also unbounded in a way weights are not: the cache grows with every
token generated, and it grows again with every simultaneous conversation.

> **📐 Formula**
>
> `KV bytes per token = 2 × layers × kv_heads × head_dim × bytes_per_element`
>
> The leading 2 is for keys and values. Every other term comes from the model's `config.json`.

The important property: **KV cache scales with batch size and sequence length. Weights do not.**
A model that fits comfortably serving one user can fall over serving thirty-two, and the failure
arrives suddenly rather than gradually.

## Pricing our model

Open `config.json` for Qwen2.5-1.5B-Instruct. The terms you need:

| Term | Config key | Value |
|---|---|---|
| Layers | `num_hidden_layers` | 28 |
| KV heads | `num_key_value_heads` | 2 |
| Head dimension | `head_dim` | 128 |
| Parameters | (model card) | ~1.54 B |
| Precision | FP16 | 2 bytes |

Now substitute.

**Weights:**

```
1.54e9 parameters × 2 bytes = 3.08 GB
```

**KV cache per token:**

```
2 × 28 layers × 2 kv_heads × 128 head_dim × 2 bytes = 28,672 bytes ≈ 28 KB
```

**KV cache at realistic sizes:**

```
4,096 tokens, batch 1   →  28 KB × 4,096          ≈ 112 MB
4,096 tokens, batch 32  →  28 KB × 4,096 × 32     ≈ 3.6 GB
```

Two things to notice.

**First:** at batch 1 the KV cache is a rounding error next to 3.08 GB of weights. At batch 32 it
is *larger than the weights*. If you planned memory by looking only at model size, you planned for
a workload nobody has.

**Second:** look at `num_key_value_heads`. It is 2, while this model has 12 attention heads. That
is **grouped-query attention** — several attention heads share one set of keys and values instead
of each having its own. It makes the KV cache six times smaller than it would otherwise be, and it
is a large part of why a small modern model can hold a long conversation at all.

## The speed limit nobody mentions

Here is the idea that reframes everything.

During decode, producing **one** token requires reading **every weight in the model**. All 3.08 GB
of them, from memory, to produce a single token. Then again for the next token.

So decode speed is not limited by how fast your processor can multiply. It is limited by how fast
your machine can move bytes out of memory.

> **📐 Formula**
>
> `decode ceiling (tokens/sec) ≈ memory bandwidth (bytes/sec) ÷ weight bytes`

Put your own machine's numbers in. A typical laptop with DDR5 memory has somewhere around
50 GB/s of bandwidth:

```
50e9 bytes/sec ÷ 3.08e9 bytes = ~16 tokens/sec
```

That is a ceiling. You will measure below it — the calculation assumes perfect memory utilization,
which nothing achieves. Landing somewhere between 30% and 90% of your ceiling is a normal, healthy
result.

> **⚠️ This is a bound, not a target**
>
> If you measure *above* your ceiling, your arithmetic is wrong — usually the parameter count or
> the precision. If you measure far below it, something is misconfigured. Landing comfortably
> below it is exactly what should happen.

This is what "**memory-bandwidth-bound**" means, and it explains a result that otherwise looks
absurd: adding processor cores to a decode-heavy workload often changes nothing, because the cores
were never the constraint. They were waiting for memory.

Prefill is the opposite. It is **compute-bound** — it does a great deal of arithmetic per byte it
loads, so it genuinely uses the processor and genuinely benefits from a faster one.

Different phase. Different bottleneck. Different fix. This is lesson 1.1 with numbers attached.

## Practice

### 1. The fit question

You have a **16 GB GPU**. You want to serve a **7B model in FP16** with **batch size 16** at
**8,192 tokens** of context. The model has 32 layers, 8 KV heads, and head dimension 128.

Does it fit?

<details>
<summary>Answer</summary>

**Weights:** `7e9 × 2 bytes = 14 GB`. That already consumes 14 of your 16 GB.

**KV per token:** `2 × 32 × 8 × 128 × 2 = 131,072 bytes = 128 KB`

**KV total:** `128 KB × 8,192 × 16 ≈ 16.8 GB`

You need roughly **30.8 GB** and you have 16. It does not fit — and not narrowly.

What would you change? Any of these work: quantize the weights (module 4), reduce the batch size,
reduce the maximum context length, or rent a bigger GPU. Which one you pick depends on what your
product needs, and you will make exactly this decision in module 7.
</details>

### 2. The bandwidth question

Find your own machine's memory bandwidth, or use 50 GB/s if you cannot.

Compute your predicted decode ceiling for Qwen2.5-1.5B in FP16.

**Write the number down.** The lab in lesson 1.4 measures against it.

> **Finding your memory bandwidth**
>
> - **Apple Silicon:** published per chip — M1 ~68 GB/s, M1 Pro ~200 GB/s, M2 ~100 GB/s, M3
>   ~100 GB/s. Check your specific model
> - **DDR4-3200 dual channel:** ~51 GB/s
> - **DDR5-5600 dual channel:** ~89 GB/s
> - **Cannot find it:** use 50 GB/s. The point is the comparison, not the precision

## Visual: where the memory goes

Picture a bar chart with memory on the vertical axis and batch size along the bottom — 1, 8, and
32.

Each bar has two bands. The lower band is the weights: **identical in all three bars**, because
weights do not care how many users you have. The upper band is the KV cache, and it triples, then
quadruples again, until at batch 32 it is taller than the weights beneath it.

Draw a horizontal dashed line at 16 GB. The batch-32 bar crosses it.

That picture is the whole lesson. Weights are the floor you pay to get started. The KV cache is
what determines how many people you can serve at once.

## Key takeaways

- Memory = **weights** (fixed) + **KV cache** (grows with batch size × sequence length)
- Both come from `config.json` and arithmetic — no benchmark required to predict fit
- The KV cache is negligible at batch 1 and dominant at batch 32; plan for the batch size you
  will actually run
- Grouped-query attention shrinks the KV cache substantially; check `num_key_value_heads`
- **Decode is memory-bandwidth-bound.** Its speed ceiling is `bandwidth ÷ weight bytes`
- Prefill is compute-bound. Different bottleneck, different fix

## What's next

You can now predict what your machine *should* do. Next you will learn to measure what it actually
does — in a way that survives someone checking your work.
