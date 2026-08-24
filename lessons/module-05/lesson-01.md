# Lesson 5.1 — What Makes a Benchmark Trustworthy

**Module 5: Benchmarking and Performance Tuning** · 12 minutes · CPU

---

## Introduction

You have five variants of a model and a results file assembled slightly differently each time.
Some runs had a warmup, some may not have. Some were taken while a browser was open. The prompt
lengths varied.

That is normal for learning. It is not good enough to make a recommendation with, and starting in
module 7 you will be spending money based on these numbers.

This module fixes the measurement, then teaches you to read it. Here is the standard everything
follows from:

> A benchmark is trustworthy when **someone who distrusts your conclusion can reproduce it and get
> the same answer.**

That is a higher bar than "I measured it." It means your method has to be visible, your conditions
have to be stated, and your numbers have to be stable enough that a repeat run agrees.

## The five requirements

### 1. Warm up, and discard the warmup

The first run pays for lazy loading, cold file caches, memory allocation, and any just-in-time
compilation. Including it in your measurement makes every subsequent optimization look better than
it is — because your **baseline** absorbed the startup cost and your optimized version did not.

You have been doing this since module 1. From here it is a rule, not a suggestion.

### 2. Repeat, and report the variance

One run measures one run.

Report the median and the spread. If your three runs vary by 20%, **that variance is a finding**.
It usually means something is interfering — thermal throttling, background load, or a genuinely
noisy system — and it needs to be understood before the numbers mean anything.

Reporting only the best of several runs is the most common form of accidental dishonesty in
performance work. It is not usually deliberate; people simply re-run until they get a number they
like, and stop.

### 3. State the workload

"It does 40 tokens per second" is meaningless.

Forty tokens per second at what prompt length? What output length? What concurrency? What
precision? Module 1 established that request shape changes everything, so a throughput number
without its shape cannot be compared to anything — including your own earlier measurement.

### 4. Control the conditions

Same machine. No background load. Plugged in. And think about thermal state: laptops throttle, and
a benchmark that runs for ten minutes may be measuring your cooling system rather than your model.

If your last configuration in a sweep is consistently slower than the first, suspect heat before
you suspect the configuration.

### 5. Report percentiles

From module 1, lesson 1.3. Now non-negotiable: p50, p90, p99. Never a bare mean.

## The requirement specific to this domain

There is a sixth, and it is the one people miss.

**Your workload shape must match what you will actually deploy.**

A summarization workload (2,000 tokens in, 100 out) and a chat workload (30 in, 500 out) stress
opposite parts of the system. Benchmarking one and deploying the other produces a capacity plan
that is confidently wrong — you will have optimized prefill and shipped a decode-bound service, or
the reverse.

The practical approach, and what this module's lab does: **fix at least two shapes and hold them
constant across every comparison.** One prefill-heavy, one decode-heavy. Then you can see not just
which variant is fastest, but whether the ranking changes between shapes — which, as you will
discover in lesson 5.4, it does.

## Anti-patterns you will encounter

You will see all of these in vendor material. Recognizing them is part of the skill.

- **Best-of-N reported as the result.** Run it ten times, publish the fastest
- **Benchmarking at concurrency 1 and extrapolating to production.** Single-request performance
  says almost nothing about behaviour under load, as module 3 demonstrated
- **Comparing across different hardware, precisions, or prompt lengths without saying so**
- **Reporting a mean latency with no tail**
- **Measuring a warm model against a cold competitor.** Subtle, common, and completely invalidating

## Two reports of the same experiment

Here is what you would have written in module 2:

> *"ONNX is 1.8× faster."*

Here is a proper report of the identical experiment:

```
Model      Qwen2.5-1.5B-Instruct
Hardware   Intel i7-1260P, 4 P-cores + 8 E-cores, 32 GB DDR5-4800
Workload   prompt 512 tokens, output 128 tokens, concurrency 1
Method     3 warmup runs discarded, 10 measured runs, greedy decoding

Variant              TTFT p50   TPOT p50   tok/s median   tok/s range
PyTorch FP16           1.84 s     0.094 s        10.6      10.1 – 10.9
ONNX FP16 (tuned)      1.21 s     0.052 s        19.2      18.7 – 19.6
```

What does the second report let a reader do that the first does not?

- **Check whether the comparison was fair** — same workload, same method, both stated
- **Judge whether the difference exceeds the noise** — the ranges do not overlap, so yes
- **Reproduce it** — everything needed is on the page
- **Apply it to their own situation** — they can see this is a decode-heavy result at concurrency
  1, and reason about whether it transfers to their workload

The first report is a **claim**. The second is **evidence**.

## Practice

### 1. Critique these claims

What is missing or misleading in each?

1. *"Our engine achieves 3,000 tokens/sec."*
2. *"INT4 was 4.2× faster in our test."*
3. *"Average latency is 800 ms."*
4. *"We ran each configuration once and picked the winner."*

<details>
<summary>Answers</summary>

**1.** No concurrency, no shape, no hardware, no precision. Almost certainly *aggregate* throughput
at high concurrency, quoted in a way that invites you to read it as single-request speed. Those
differ by more than an order of magnitude.

**2.** Faster at what? Almost certainly a decode-heavy shape, which is quantization's best case.
Also worth noting: 4.2× is *above* the theoretical ceiling from module 4, which suggests the FP16
baseline was measured without a warmup — that is exactly how you manufacture an impossible
speedup.

**3.** No tail. An 800 ms mean is compatible with a p99 of 12 seconds. Module 1's ten-latency
example had a mean that described no request that happened.

**4.** No repetition, no variance. With run-to-run noise of 10–20%, a single run cannot distinguish
two configurations that differ by less than that. The "winner" may be noise.
</details>

### 2. Specify a benchmark

**Scenario:** an internal chat assistant. About 40 concurrent users during office hours. Short
prompts, long answers. The team wants to know whether their current hardware is sufficient and
whether quantization would help.

Specify the benchmark: workload shapes, concurrency levels, metrics, run counts.

<details>
<summary>Model answer</summary>

**Workload shape.** Primary: 50-token prompt, 400-token output — matches "short prompts, long
answers." Secondary: 500-token prompt, 200-token output, to represent conversations that have
accumulated history. Two shapes, because the second is what happens after ten turns.

**Concurrency levels.** 1, 10, 25, 40, 60. Include 1 for a per-request baseline, 40 because that is
the stated load, and 60 to see what happens if usage grows — you want to know where the knee is
relative to your requirement, not just whether you clear it today.

**Variants.** FP16 and INT8 at minimum, since the question explicitly asks about quantization.
Include INT4 if quality evaluation supports it.

**Metrics.** TTFT p50/p90/p99, TPOT p50/p90/p99, aggregate throughput, queue depth, and KV cache
utilization at each concurrency level.

**Runs.** Enough requests per level to make p99 meaningful — several hundred, not twenty. Three
warmup requests discarded at each level.

**Conditions to record.** Hardware, precision, engine version, and whether anything else was
running.
</details>

## Key takeaways

- A benchmark is trustworthy if **a skeptic can reproduce it**
- Warm up and discard; repeat and report variance; state the workload and the conditions
- Report **percentiles**, never a bare mean
- **Workload shape must match deployment** — pick shapes deliberately and hold them fixed across
  comparisons
- A number without its conditions is a claim, not evidence
- Best-of-N, concurrency-1 extrapolation, and unstated conditions are the anti-patterns to
  recognize

## What's next

Everything so far measures one request at a time. Servers are judged under load — and load reveals
a shape that no single-request measurement can show you.
