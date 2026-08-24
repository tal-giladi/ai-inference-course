# Module 1 Quiz — Inference Fundamentals and Metrics

**8 questions · ~20 minutes · Open notes**

You may use `config.json`, your `results.md`, and a calculator. You may not use a running model —
every question here is answerable with arithmetic and reasoning.

---

## Question 1 — Multiple choice

A request has a 3,000-token prompt and a 40-token output. Which change would most improve its
end-to-end latency?

- **A.** Quantizing the model from FP16 to INT4
- **B.** Upgrading to a machine with faster memory bandwidth
- **C.** Upgrading to a machine with a faster processor
- **D.** Increasing the batch size

---

## Question 2 — Short answer

A colleague reports: *"Our chat service got slower this week. Average latency went from 1.2 to 1.4
seconds."*

State two things wrong with this report, and name the specific measurements you would ask for.

---

## Question 3 — Calculation

A model has these properties:

```
parameters          13 B
precision           FP16
num_hidden_layers   40
num_key_value_heads 8
head_dim            128
```

You want to serve it at **8,192 tokens** of context with **batch size 8**.

**a)** Compute the weight memory.
**b)** Compute the KV cache memory.
**c)** Would this fit on a 48 GB GPU? Show your reasoning.
**d)** If not, name two changes that would make it fit, and state what each one costs you.

---

## Question 4 — Multiple choice

A student measures 22 tokens/sec on a model whose calculated bandwidth ceiling is 18 tokens/sec.

What is the most likely explanation?

- **A.** The machine has unusually efficient memory access
- **B.** There is an error in the ceiling calculation
- **C.** The measurement included the warmup run
- **D.** Grouped-query attention is reducing the bytes that need to be read

---

## Question 5 — Calculation and interpretation

Twelve request latencies, in seconds:

```
2.1  2.3  2.2  2.4  2.2  2.5  2.3  2.2  2.6  2.3  2.4  14.8
```

**a)** Compute the mean and the p50.
**b)** Explain, in one sentence, why reporting the mean here would mislead a reader.
**c)** You have 12 samples. What can you honestly say about p99? Explain.

---

## Question 6 — Practical

You measure a streamed request and record:

```
prompt        400 tokens
output        200 tokens
TTFT          1.6 s
total time    12.0 s
```

**a)** Compute TPOT.
**b)** Compute throughput for this request, stating which convention you used.
**c)** The same model on the same machine, with a 1,600-token prompt and a 200-token output,
       produces a total time of 15.1 s. Estimate its TTFT and explain your reasoning.

---

## Question 7 — Short answer

Two services run the same model on the same hardware.

- **Service A:** classification. 500-token documents in, one token out.
- **Service B:** chat. 40-token prompts in, 600 tokens out.

Both are too slow. You have budget to upgrade **one** component on **one** machine.

Which component for which service, and why? Answer for both services.

---

## Question 8 — Practical

Your teammate sends you this benchmark result and asks whether the optimization is worth shipping:

```
Before:  8.2 tokens/sec
After:   9.1 tokens/sec
```

Write the three questions you would ask before answering.

---
---

# Answer Key

## Question 1 — **C. A faster processor**

3,000 tokens in and 40 out is heavily **prefill-dominated**. Prefill is compute-bound, so faster
arithmetic is what helps.

- **A** is wrong because quantization primarily addresses memory bandwidth, which limits decode.
  With only 40 output tokens there is barely any decode to improve
- **B** is wrong for the same reason — bandwidth limits decode
- **D** improves aggregate throughput across many requests, not the latency of this one

*Tests: LO1 — identifying the dominant phase and matching a fix to it.*

## Question 2

**Two problems:**

1. **It reports a mean.** An average hides the tail. The p99 could have gone from 3 s to 30 s while
   the mean moved 0.2 s, and the p99 is what users complain about
2. **It gives a single combined latency.** That conflates prefill and decode. TTFT rising and TPOT
   rising indicate different problems with different fixes

**What to ask for:** TTFT and TPOT separately, each at p50/p90/p99, plus the workload shape (prompt
and output lengths) for both weeks — because if users started sending longer prompts, nothing is
wrong with the service at all.

*Tests: LO3 — reporting discipline, applied to a realistic report.*

## Question 3

**a) Weights**
```
13e9 × 2 bytes = 26 GB
```

**b) KV cache**
```
per token: 2 × 40 × 8 × 128 × 2 = 163,840 bytes = 160 KB
total:     160 KB × 8,192 × 8 ≈ 10.5 GB
```

**c) Does it fit on 48 GB?**
```
26 + 10.5 = 36.5 GB, plus ~2-3 GB of activations and overhead ≈ 39 GB
```
**Yes** — it fits, with roughly 9 GB of headroom. Tight but workable.

Full marks require noting the headroom for activations. A student who answers "36.5 < 48, yes" has
the right conclusion via incomplete reasoning.

**d)** If it did *not* fit, two changes:

- **Quantize to INT8** — weights drop to 13 GB, saving 13 GB. Cost: some quality degradation, which
  must be measured
- **Reduce batch size to 4** — KV cache halves to 5.25 GB. Cost: half the concurrent capacity
- **Reduce max context to 4,096** — KV cache halves. Cost: shorter conversations

*Tests: LO2 — the arithmetic that decides hardware, with the trade-offs named.*

## Question 4 — **B. There is an error in the ceiling calculation**

**You cannot exceed a bandwidth ceiling.** It is a physical bound: you cannot read the weights
faster than the memory can supply them.

Measuring above it means the calculation is wrong — most likely the parameter count, the precision,
or the memory bandwidth figure.

- **A** is wrong: efficiency can bring you *closer* to the ceiling, never past it
- **C** would make the measurement look *worse*, not better
- **D** is a distractor. GQA reduces KV cache bytes, not weight bytes, and the ceiling is about
  weights

*Tests: LO2 and LO3 — understanding that a bound is a bound. Deliberately impossible.*

## Question 5

**a)**
```
mean = 40.3 ÷ 12 = 3.36 s
sorted: 2.1 2.2 2.2 2.2 2.3 2.3 2.3 2.4 2.4 2.5 2.6 14.8
p50 = midpoint of 6th and 7th = 2.3 s
```

**b)** The mean of 3.36 s describes no request that occurred — it is 46% above the typical
experience and 77% below the worst. One outlier dragged it away from both realities.

**c)** **Essentially nothing.** With 12 samples, p99 is the maximum, and a maximum from 12 samples
tells you almost nothing about the true 99th percentile. You would need several hundred requests
before a p99 is meaningful.

Full marks require part **c** — recognizing that a percentile needs sufficient samples is the point
of the question.

*Tests: LO3 — percentile computation plus the limits of small samples.*

## Question 6

**a)**
```
decode time = 12.0 − 1.6 = 10.4 s
TPOT = 10.4 ÷ (200 − 1) = 10.4 ÷ 199 = 0.0523 s
```
Dividing by 200 gives 0.052 — nearly identical here, but mark down if the reasoning shows `÷ 200`,
because on a 5-token output the same error is 25%.

**b)**
```
200 tokens ÷ 12.0 s = 16.7 tokens/sec  (all output tokens over total time)
```
Or `1 ÷ 0.0523 = 19.1 tokens/sec` (decode rate only). **Either is acceptable if stated.** Full marks
require naming the convention.

**c)** The prompt is 4× longer, so **TTFT should be roughly 4× higher: about 6.4 s**.

Check: `15.1 − 6.4 = 8.7 s` of decode for 199 tokens = 0.0437 s TPOT — close to the original
0.0523, which is consistent with TPOT being largely independent of prompt length.

Full marks require the reasoning, not just the number.

*Tests: LO1 and LO3 — the TPOT off-by-one and the prefill/decode independence.*

## Question 7

**Service A (classification, prefill-dominated): upgrade the processor.**
500 tokens in and one out is almost pure prefill, which is compute-bound. Faster arithmetic
directly reduces TTFT, which here is essentially the whole request.

**Service B (chat, decode-dominated): upgrade memory bandwidth.**
40 tokens in and 600 out means 600 sequential decode steps, each reading all the weights. Faster
memory raises the ceiling. A faster processor would mostly wait.

The point: **same model, same hardware, opposite upgrades.** The workload decides.

*Tests: LO1 — applying the phase distinction to a purchasing decision.*

## Question 8

Any three of:

1. **What was the workload shape?** Prompt length, output length, concurrency. An 11% gain on one
   shape may be zero on another
2. **How many runs, and what was the variance?** If run-to-run spread is ±10%, this difference is
   indistinguishable from noise
3. **Was there a warmup, and was it applied to both?** Measuring a warm "after" against a cold
   "before" manufactures improvements
4. **What is the bandwidth ceiling?** If 8.2 was already at 90% of ceiling, 9.1 is near the physical
   limit and there is nothing left to gain
5. **What did it cost?** Complexity, load time, or maintenance burden

*Tests: LO3 — the reporting standard, applied critically to someone else's claim.*
