# Module 5 Quiz — Benchmarking and Performance Tuning

**7 questions · ~25 minutes · Open notes**

---

## Question 1 — Critique

A vendor publishes:

> *"Our inference engine delivers 4,200 tokens/sec — 3.8× faster than the leading alternative.
> Average latency: 340 ms."*

List four things you would need to know before believing this comparison is fair.

---

## Question 2 — Interpretation

| Concurrency | Throughput (tok/s) | p50 (s) | p99 (s) | Queue depth |
|---|---|---|---|---|
| 1 | 31 | 4.2 | 4.4 | 0 |
| 4 | 118 | 4.6 | 5.1 | 0 |
| 8 | 205 | 5.4 | 6.8 | 0 |
| 16 | 268 | 8.9 | 13.1 | 2 |
| 32 | 291 | 17.2 | 29.4 | 11 |
| 64 | 294 | 34.8 | 61.7 | 34 |

**a)** Where is the knee? Justify it with two pieces of evidence.
**b)** Choose an operating point for a requirement of "p99 under 10 seconds."
**c)** Choose an operating point for "maximize throughput, latency irrelevant." Explain why your
answer might not be the highest concurrency in the table.

---

## Question 3 — Diagnosis

For each set of measurements, name the bottleneck and the one change you would make.

**a)** TPOT 88 ms. Measured 11.4 tok/s. Calculated ceiling 13 tok/s. All cores at 35%.

**b)** TTFT grows linearly with prompt length. TPOT flat. CPU pinned at 100% during the first
second of each request.

**c)** Throughput plateaus at concurrency 12 regardless of added load. Server reports queue depth 0
and GPU utilization 40%.

**d)** Deployment serves 25 concurrent users fine. At 30 it returns errors. KV cache was at 96% at
25 users.

---

## Question 4 — Multiple choice

You benchmark five model variants under a chat-shaped workload and rank them. Your colleague plans
to deploy the winner for a document summarization service.

What is the problem?

- **A.** Nothing — the fastest variant is the fastest variant
- **B.** Chat is decode-dominated and summarization is prefill-dominated, so the ranking may not
  transfer
- **C.** The benchmark should have used more concurrency
- **D.** Summarization requires a different model architecture

---

## Question 5 — Short answer

Your load test shows throughput plateauing at 140 tok/s. Before concluding you have found your
server's capacity, what is the one check you must perform, and what would confirm or rule out the
alternative explanation?

---

## Question 6 — Practical

You are asked to benchmark a new deployment. Write the header block you would put at the top of
your report — every field a skeptical reader needs.

---

## Question 7 — Judgment

A team has spent three weeks tuning thread counts, buffer allocation, and graph optimization
settings. They have improved throughput from 12.1 to 13.0 tokens/sec. Their calculated bandwidth
ceiling is 14 tokens/sec.

**a)** What should you tell them?
**b)** What should they have done first?
**c)** What is the only remaining lever with meaningful headroom?

---
---

# Answer Key

## Question 1

Any four of:

1. **Concurrency.** 4,200 tok/s is almost certainly aggregate throughput at high concurrency, not
   single-request speed. Quoted alongside a 340 ms latency figure, it invites the reader to conflate
   them
2. **Workload shape.** Prompt and output lengths. A prefill-heavy shape and a decode-heavy shape
   produce completely different numbers on the same hardware
3. **Hardware, for both systems.** Was the "leading alternative" run on the same machine?
4. **Precision.** Comparing a quantized engine against an FP16 alternative is not an engine
   comparison
5. **Method.** Warmup, run counts, and whether both systems were warm
6. **The latency tail.** "Average latency" hides the p99, and at the concurrency implied by 4,200
   tok/s the tail is likely bad
7. **Which engine version**, and whether the alternative was tuned at all

*Tests: LO1 — critical reading of a performance claim.*

## Question 2

**a) Between concurrency 8 and 16.**

Two pieces of evidence:

1. **Queue depth leaves zero** between 8 and 16 — the cleanest single indicator. Requests have begun
   waiting rather than being served immediately
2. **The throughput/latency trade turns bad.** From 8→16 throughput gains 31% while p99 nearly
   doubles. From 16→32 throughput gains 8.6% while p99 more than doubles again

**b) Concurrency 8** (p99 6.8 s, comfortably under 10 s) delivering 205 tok/s. Concurrency 16 gives
p99 13.1 s, which violates the requirement. You could test 10–12 to find the exact boundary, but 8
is the safe answer with margin.

**c) Concurrency 32, not 64.**

64 delivers 294 tok/s versus 32's 291 — a **1% gain** for double the latency. Even when latency is
"irrelevant," there is no reason to accept it for nothing. And a deeper queue means more memory
held by waiting requests and a longer drain if you need to stop.

Full marks require recognizing that the highest concurrency is not the throughput answer.

*Tests: LO2 — reading the curve and letting the requirement choose.*

## Question 3

**a) Memory bandwidth — and it is healthy.** 11.4 ÷ 13 = **88% of ceiling**, which is excellent.
Cores at 35% is the signature of waiting on memory, not compute. **The change: none.** Set
expectations. If more speed is genuinely required, quantization is the only meaningful lever.

**b) Compute-bound prefill.** TTFT scaling with prompt length plus full CPU utilization during the
prefill window. **The change:** faster processor or a GPU. Note this workload would gain little from
quantization.

**c) The client.** Queue depth 0 and 40% GPU utilization at every level means the server never
received more than 12 concurrent requests. **The change:** more client workers or multiple client
processes, then re-run the sweep.

**d) Memory capacity.** 96% cache utilization at 25 users means 30 exhausts it, and the errors are
rejections. **The change:** quantize to free VRAM for cache — this increases capacity rather than
rationing it. Reducing `max_model_len` or `max_num_seqs` would make it degrade gracefully but would
not serve more users.

*Tests: LO3 — including a healthy system, a client-side bottleneck, and a case where the fix is
"nothing."*

## Question 4 — **B. The ranking may not transfer**

Chat (short prompt, long output) is decode-dominated, so quantization and bandwidth optimizations
dominate the ranking. Summarization (long prompt, short output) is prefill-dominated, where those
advantages largely disappear and compute-side optimizations matter more.

The variants can and do reorder between the two shapes. Benchmarking one and deploying the other is
exactly the mistake lesson 5.1 warns about.

*Tests: LO1 — workload shape as a first-class benchmark parameter.*

## Question 5

**Check whether the client is the bottleneck.**

**Confirming it is the server:** the server reports non-zero queue depth and high utilization —
requests are waiting because the server is genuinely full.

**Confirming it is the client:** the server reports queue depth 0 and low utilization while
throughput is flat — the server always had spare capacity and simply was not given more work.

Until this check is done, the plateau tells you about your load generator, not your server.

*Tests: LO2 — the check that determines whether the whole measurement is meaningful.*

## Question 6

```markdown
# Benchmark Report

**Model:**          [name, parameter count, precision]
**Variant:**        [PyTorch / ONNX / vLLM, and any quantization]
**Hardware:**       [processor or GPU, core count, memory size and type]
**Memory bandwidth:** [GB/s] (calculated decode ceiling: [n] tok/s)
**Engine version:** [exact version]
**Workload:**       prompt [n] tokens, output [n] tokens, concurrency [n]
**Method:**         [n] warmup runs discarded, [n] measured runs, greedy decoding
**Conditions:**     [background load, power state, region if remote]
**Date:**           [date]

## Results

| Variant | TTFT p50 | TTFT p99 | TPOT p50 | tok/s | p50 | p90 | p99 | Spread |
|---------|----------|----------|----------|-------|-----|-----|-----|--------|

**Throughput convention:** [aggregate over wall-clock / per-request decode rate]
```

Full marks require: hardware, workload shape, concurrency, method including warmup, percentiles,
and variance. Credit for the throughput convention and the date.

*Tests: LO1 — the reporting standard, produced rather than recognized.*

## Question 7

**a)** They are at **13.0 ÷ 14 = 93% of their bandwidth ceiling.** The system is performing
essentially as physics allows. There is at most 7% left, and the last few percent of a ceiling is
never reachable. **Three weeks of work bought 7% and there is nothing meaningful remaining on this
path.**

**b) Diagnosed the bottleneck before optimizing.** A single ceiling calculation at the start would
have shown they began at 12.1 ÷ 14 = 86% — already close to the limit. Session and thread tuning
(module 5's lever 4) delivers tens of percent at best, and only when you are far from the ceiling.

**c) Quantization.** It is the only lever that changes the ceiling itself, by reducing the weight
bytes in the denominator. INT8 would roughly double the ceiling to 28 tok/s, at which point their
current tuning would have room to matter again.

*Tests: LO3 — the module's central discipline, framed as a costly mistake already made.*
