# Lesson 5.3 — Finding the Bottleneck

**Module 5: Benchmarking and Performance Tuning** · 10 minutes · CPU

---

## Introduction

Your deployment is slower than you want. You have four techniques available and a limited amount
of time.

Applying the wrong one is not neutral — it is a day of work for no measurable result, and it
happens constantly. Someone spends a week tuning thread counts on a workload that was limited by
memory bandwidth, and ends up with a 3% improvement and a theory about why the technique is
overrated.

This lesson is the diagnostic procedure that prevents that.

## The four candidates

| Bottleneck | Symptoms | Confirm by | Fix |
|---|---|---|---|
| **Memory bandwidth** | Decode slow, TPOT high; throughput near the calculated ceiling; extra cores change nothing | Compare measured tok/s against `bandwidth ÷ weight bytes` | Quantize (module 4); smaller model; higher-bandwidth hardware |
| **Compute** | Prefill slow, TTFT high on long prompts; processor fully utilized; scales with core count | Watch utilization during prefill; vary prompt length | Faster processor or GPU; better kernels; shorter prompts |
| **Memory capacity** | Low concurrency ceiling; KV cache at 100%; requests queue while compute idles; OOM at higher batch | Watch KV cache utilization and queue depth together | Quantize; lower max model length; lower max sequences; more VRAM |
| **Network / client** | Throughput plateaus with server idle and queue depth zero; unexplained gaps in latency | Compare client-measured against server-measured latency | More client concurrency; multiple client processes; check payload size and locality |

## The reasoning behind the table

Do not memorize it. Understand why each bottleneck lands where it does, and you can reconstruct
it.

**Each bottleneck has a signature in *which* metric is bad:**

- **TPOT is bad → memory bandwidth.** TPOT measures decode, decode reads all the weights per
  token, so a bad TPOT points at how fast bytes move
- **TTFT is bad → compute.** TTFT measures prefill, prefill is arithmetic-heavy, so a bad TTFT
  points at how fast arithmetic happens
- **Queue depth is deep while compute is idle → memory capacity.** The scheduler wants to admit
  more sequences and cannot find cache blocks for them. Nothing is compute-limited; the memory ran
  out
- **Client and server disagree about latency → network or client.** The server thinks it answered
  in 200 ms; the client measured 900 ms. The missing 700 ms happened outside the server

This is why module 1 insisted on measuring TTFT and TPOT separately rather than reporting one
latency figure. **A combined number cannot distinguish a bandwidth problem from a compute problem,
and those need opposite fixes.** That insistence pays off here.

## The levers, ranked

You now have all four techniques from Part One:

1. **Quantization** (module 4) — usually the largest single win for decode, and it frees memory as
   a side effect. Often fixes two bottlenecks at once
2. **Batching configuration** (module 3) — large throughput gains at concurrency, at the cost of
   per-request latency
3. **Engine choice** (modules 2 and 3) — matching engine to workload can be a step change in
   either direction
4. **Session and thread tuning** (module 2) — real, but usually tens of percent rather than
   multiples

> **The ordering rule**
>
> **Measure first. Then apply the lever that matches the bottleneck you found.**
>
> Applying lever 4 to a memory-bandwidth problem is the most common waste of time in this field.

## Three diagnostic cases

### Case 1

Serving a 7B model in FP16 on a 16 GB GPU. Throughput plateaus at concurrency 4. KV cache
utilization 100%, GPU compute utilization 35%, queue depth 12.

<details>
<summary>Diagnosis and fix</summary>

**Memory capacity.**

The weights consume 14 of 16 GB, leaving under 2 GB for KV cache. The scheduler cannot admit more
than about four sequences because there are no blocks to give them. Compute is idle at 35% —
the GPU is not the constraint. Queue depth of 12 confirms demand exists.

**Fix:** quantize to INT8 (7 GB of weights) or INT4 (3.5 GB), freeing 7–10 GB for cache.

**Expected effect:** a large concurrency increase — potentially 4× to 6× more concurrent
sequences — plus a modest per-request speedup from the bandwidth reduction. This is the case where
quantization fixes the thing you did not quantize for.
</details>

### Case 2

A CPU deployment. TPOT is 95 ms. Measured throughput 10.5 tok/s. Calculated bandwidth ceiling 16
tok/s. All cores at 40% utilization.

<details>
<summary>Diagnosis and fix</summary>

**Memory bandwidth — and it is performing normally.**

10.5 ÷ 16 = **66% of the theoretical ceiling.** That is squarely in the healthy range from module
1. Cores at 40% is exactly what memory-bound work looks like: the processor is waiting, not
working.

**Fix:** quantization is the only meaningful lever. More cores will not help — they would also be
waiting.

**The correct action may be to stop.** This system is performing as physics allows. If 10.5 tok/s
is not enough, the honest answer is quantize or get faster memory, not "tune harder."
</details>

### Case 3

A GPU deployment behind a load generator. Throughput flat at 140 tok/s from concurrency 8 upward.
Server reports queue depth 0, GPU utilization 45%.

<details>
<summary>Diagnosis and fix</summary>

**The client.**

Queue depth zero and 45% GPU utilization at every concurrency level means the server always had
spare capacity. It never received more than 8 concurrent requests.

**Fix:** more client workers, or multiple client processes. Then re-run the sweep.

Until that is done, this benchmark tells you about your load generator and nothing about your
server.
</details>

> **Case 2 is the one to remember.**
>
> Sometimes the correct diagnosis is **"nothing is wrong."** Recognizing a healthy system and
> stopping is a skill, and it is rarer than it should be. The alternative is spending a week
> tuning something that was already at 66% of its physical limit.

## Practice

Diagnose each and prescribe one change.

**1.** TTFT rises sharply with prompt length. TPOT is flat and near the calculated ceiling. All
cores pinned at 100% during the first second of each request, then dropping.

**2.** A deployment serves 30 concurrent users comfortably. At 35 it starts returning errors. KV
cache utilization was at 94% at 30 users.

**3.** Measured throughput is 14 tok/s against a calculated ceiling of 16 tok/s. Latency is stable.
Queue depth is 0. The team wants it faster.

**4.** p99 latency is 4× p50. Throughput is well below the knee. Queue depth is 0 most of the time
but occasionally spikes to 15.

<details>
<summary>Answers</summary>

**1. Compute-bound prefill.** TTFT scaling with prompt length plus full utilization during the
prefill window is the signature. TPOT near ceiling means decode is fine. Fix: a faster processor
or a GPU, or shorten prompts. Note this workload would gain little from quantization — module 4,
lesson 4.1.

**2. Memory capacity.** 94% cache utilization at 30 users means 35 exhausts it, and the errors are
rejections. Fix: reduce max model length, reduce max sequences to fail gracefully rather than
erroring, or quantize to free cache. Quantizing is the fix that increases capacity rather than
just managing the shortage.

**3. Nothing is wrong.** 14 ÷ 16 = 87.5% of ceiling — excellent. This system is close to its
physical limit. The only real lever is quantization or faster memory. The correct response is to
set expectations rather than tune.

**4. Two plausible causes, and one measurement distinguishes them.** Intermittent queueing (the
spikes to 15) would explain a bad tail — but so would bursty client behaviour or occasional
unusually long requests. **The distinguishing measurement:** correlate the slow requests with the
queue depth spikes. If the p99 requests are the ones that arrived during a spike, it is queueing
and you need more capacity or smoother admission. If they are not, look at whether those specific
requests had unusual shapes.
</details>

## Key takeaways

- Four bottlenecks — **memory bandwidth, compute, memory capacity, client/network** — each with a
  distinct metric signature
- **TPOT** points at bandwidth; **TTFT** points at compute; **queue depth with idle compute**
  points at capacity; a **client/server latency gap** points at the client
- Levers ranked: quantization, batching configuration, engine choice, session tuning
- **Match the lever to the measured bottleneck.** Never optimize before diagnosing
- Quantization often fixes two bottlenecks at once — bandwidth and capacity
- **Recognizing a healthy system is a skill.** Sometimes the answer is that nothing is wrong

## What's next

Every technique from Part One is now in hand, along with a procedure for choosing between them.
Measure them all properly, in one table, and produce the artifact that Part Two deploys and the
capstone argues from.
