# Lesson 5.2 — Load and the Saturation Curve

**Module 5: Benchmarking and Performance Tuning** · 11 minutes · CPU

---

## Introduction

You have already drawn this curve. In module 3's lab you swept concurrency, plotted throughput and
latency together, and marked the point where one flattened and the other turned upward.

This lesson names the parts, explains the mechanism, and adds the one check that stops you
misreading it entirely.

## Generating load

A load generator issues requests at **controlled concurrency** — holding N requests in flight at
all times — rather than firing as fast as it can.

### Closed-loop versus open-loop

**Closed-loop** holds N requests in flight. When one returns, it sends another. It cannot overload
the server, because it self-throttles: if the server slows down, the client naturally sends less.

**Open-loop** sends at a fixed rate regardless of what the server is doing. It *can* overload the
server, which is how you discover what overload looks like.

They measure different things. Closed-loop measures **capacity** — how much work the system can
sustain. Open-loop measures **behaviour past capacity** — what happens when demand exceeds what
you can serve.

This course uses closed-loop, because we want to find the operating point. Know the distinction
exists, because a closed-loop benchmark will never show you a queue growing without bound, and
that is a real production failure mode.

### The check people skip

> **⚠️ Your client can be the bottleneck**
>
> A single-threaded Python client, doing tokenization and JSON parsing between requests, can become
> the limit before the server does.
>
> The resulting curve looks **exactly** like server saturation: throughput plateaus, and adding
> concurrency does not help.
>
> **The distinguishing check:** if throughput plateaus while the server reports low utilization and
> a queue depth of zero, the server is not the problem. It never received more work.

This is the single most common way a load test lies to you, and it is easy to check because you
already know how to read the server's metrics from module 3.

## The saturation curve

Sweep concurrency, plot throughput and latency together. Three regions:

**Underloaded.** Throughput rises nearly linearly with concurrency. Latency barely moves. The
machine has spare capacity, and each additional request gets served without displacing anyone.

**The knee.** Throughput growth flattens. Latency begins climbing. This is capacity.

**Saturated.** Throughput is flat, or falling. Latency rises steeply — roughly linearly with
concurrency — because requests spend an increasing fraction of their life waiting rather than
being served. Adding load past this point buys nothing and costs every user.

> **The operational rule: run at or slightly below the knee.**
>
> Past it, you are paying in latency for throughput you are not receiving.

**Why latency rises past the knee**, mechanically: the server can only work on so many sequences at
once. Beyond that, arriving requests queue. Queueing time adds to end-to-end latency but adds
nothing to throughput — the machine was already busy. **Queue depth**, which you watched in module
3, is the direct evidence.

## A worked curve

Measured on the reference machine, vLLM serving Qwen2.5-1.5B, chat-shaped workload:

| Concurrency | Throughput (tok/s) | p50 (s) | p99 (s) | Queue depth |
|---|---|---|---|---|
| 1 | 19 | 6.7 | 6.9 | 0 |
| 5 | 78 | 8.1 | 9.4 | 0 |
| 10 | 121 | 10.6 | 14.2 | 1 |
| 25 | 148 | 21.4 | 38.1 | 9 |
| 50 | 152 | 42.8 | 79.5 | 28 |

Read it carefully.

**Concurrency 1 → 5.** Throughput quadruples, 19 to 78. Latency rises 21%. Excellent trade — this
is the underloaded region, and you should absolutely be running here rather than at concurrency 1.

**Concurrency 5 → 10.** Throughput rises 55%. Latency rises 31%. Still a good trade.

**Concurrency 10 → 25.** Throughput gains 22% — 121 to 148. p50 latency **doubles**. p99 nearly
**triples**, 14.2 to 38.1 seconds. This is a bad trade for anything interactive and an acceptable
one for a batch job.

**Concurrency 25 → 50.** Throughput gains 2.7%. Latency doubles again. This is pure loss.

**The knee sits around concurrency 10–15.**

Notice the cleanest single indicator: **queue depth leaves zero between concurrency 5 and 10.**
That transition is the knee announcing itself. Throughput and latency curves require
interpretation; queue depth becoming non-zero is a fact.

## Practice

### 1. Find the knee

| Concurrency | Throughput (tok/s) | p99 (s) |
|---|---|---|
| 1 | 42 | 3.1 |
| 4 | 158 | 3.4 |
| 8 | 291 | 4.0 |
| 16 | 380 | 7.2 |
| 32 | 402 | 15.8 |
| 64 | 405 | 32.4 |

Where is the knee? Justify it in one sentence.

<details>
<summary>Answer</summary>

**Between 16 and 32.**

From 8 to 16, throughput rises 31% for an 80% latency increase — still arguably worthwhile. From
16 to 32, throughput rises 5.8% while p99 latency more than doubles. From 32 to 64, throughput
rises 0.7% while latency doubles again — pure waste.

The knee is around **concurrency 16–24**, and running above 32 is strictly worse for everyone.
</details>

### 2. Choose an operating point

Same table. Two different requirements:

**a)** p99 must stay under 15 seconds.
**b)** Maximize throughput; latency is irrelevant.

<details>
<summary>Answers</summary>

**a) Concurrency 32.** It delivers 402 tok/s at a p99 of 15.8 s — which slightly exceeds the
requirement, so realistically you would run at concurrency 24 or so and measure, or run at 16 (7.2
s p99, 380 tok/s) for comfortable margin. Note you give up only 5% of throughput for a 2× latency
improvement.

**b) Concurrency 64,** technically — but it delivers 0.7% more throughput than 32 while doubling
latency, so even for a batch job there is no reason to go there. **32 is the sensible answer even
when latency does not matter**, because you gain essentially nothing past it.

The lesson: **the curve does not choose for you. The requirement does.** And sometimes the
requirement points at the same place regardless.
</details>

### 3. Diagnose a suspicious curve

Throughput plateaus at concurrency 8 and never rises again, no matter how much concurrency you
add. The server reports **queue depth 0** and **low utilization** throughout.

<details>
<summary>Answer</summary>

**The client is the bottleneck, not the server.**

Queue depth zero means the server always had capacity to spare — nothing was ever waiting. Low
utilization confirms it was not working hard. The server is not receiving more than 8 concurrent
requests regardless of what your load generator thinks it is sending.

Likely causes: a single-threaded client, a connection pool capped at 8, or client-side work
(tokenization, JSON serialization) serializing the requests.

**Fix:** more client workers or multiple client processes, then re-run the sweep. Until then, the
curve tells you about your client and nothing about your server.
</details>

## Key takeaways

- Load generators hold requests in flight; **closed-loop self-throttles, open-loop can overload**
- The saturation curve has three regions: **underloaded, knee, saturated**
- The **knee is your capacity** — run at or slightly below it
- **Queue depth leaving zero** is the clearest single indicator of the knee
- Past the knee, extra load buys latency for everyone and throughput for no one
- **Verify the client is not the bottleneck** before believing any plateau

## What's next

You can now see *that* you are limited, and at what load. The next question is the one that tells
you what to do about it: limited **by what**?
