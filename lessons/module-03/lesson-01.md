# Lesson 3.1 — The Waste in the Obvious Approach

**Module 3: vLLM and Continuous Batching** · 12 minutes · CPU

---

## Introduction

Every measurement you have taken so far assumed one request at a time. That is a reasonable way to
learn, and it is not how servers work.

Fifty requests arrive at once and you have one GPU. What do you do?

This lesson works through the two obvious answers and shows you exactly how much of an expensive
machine each one wastes. The next lesson shows what a purpose-built server does instead. The
arithmetic here is the reason that fix exists, so do it properly.

## Option one: one at a time

Handle each request fully, then start the next. Correct, simple, and it wastes almost the entire
machine.

Module 1 told you why. Decode is memory-bandwidth-bound: producing one token requires reading
every weight in the model. All 3.08 GB, per token.

Now here is the thing that makes batching work. Reading those same 3.08 GB of weights to produce
**fifty tokens for fifty different requests** costs barely more than reading them for one. The
weights are the expensive part, and they get read once either way.

Serially, you pay the weight-reading cost fifty times and get fifty tokens. In a batch, you pay it
once and get fifty tokens.

That is not a small optimization. It is close to a fifty-fold difference in the dominant cost, and
it is why nobody serves LLMs one request at a time.

## Option two: static batching

Group the requests, run them together, return the results. This is what any reasonable engineer
tries next, and it is a large improvement over serial.

It also has a flaw that stays invisible until you look at the shape of real traffic.

**Requests in a batch finish at different times.**

Batch eight chat requests. One user asks a yes/no question and gets a 20-token answer. Another
asks for an explanation and gets 500 tokens. The batch runs until the **longest** member finishes.

So the request that completed at token 20 sits in its slot for another 480 steps. It computes
padding. It holds memory. It produces nothing. And its user — who asked the shortest question —
has been waiting the entire time.

> **The key consequence**
>
> With static batching, your effective batch size **decays over the life of the batch**. You start
> with eight useful slots and end with one, and you paid for eight the whole way.

## Doing the arithmetic

Eight requests with these output lengths:

```
20   35   50   80   120   200   350   500
```

**Useful work:**

```
20 + 35 + 50 + 80 + 120 + 200 + 350 + 500 = 1,355 tokens
```

**What you paid for:** the batch runs until the longest request finishes, which is 500 steps. All
eight slots are occupied for all 500 steps.

```
8 slots × 500 steps = 4,000 slot-steps
```

**Utilization:**

```
1,355 ÷ 4,000 = 33.9%
```

Two-thirds of the machine's time computed nothing.

### The picture

Draw a timeline. Eight rows, one per request, time running left to right.

Each row is shaded solid while its request is actually generating, and hatched once it has
finished but is still occupying its slot. Row one — the 20-token request — is a tiny solid sliver
followed by an enormous hatched bar. Row eight is solid all the way across.

The result is a staircase of waste, with one long bar at the bottom holding everything else
hostage.

And note what the picture shows about latency: **the 20-token request took as long as the
500-token one**, from its user's point of view. The fastest question got the slowest answer.

## Practice

Compute utilization for two more workloads. Same eight slots, same method.

### Workload 1 — uniform

Eight requests, all exactly **100 tokens**.

<details>
<summary>Answer</summary>

Useful: `8 × 100 = 800` tokens.
Paid: the longest is 100, so `8 slots × 100 steps = 800` slot-steps.
Utilization: **100%.**

Static batching is *perfect* here. Nothing is wasted, because nothing finishes early.
</details>

### Workload 2 — skewed

Eight requests: **seven at 30 tokens, one at 600**.

<details>
<summary>Answer</summary>

Useful: `(7 × 30) + 600 = 810` tokens.
Paid: `8 × 600 = 4,800` slot-steps.
Utilization: **16.9%.**

Worse than the first example. Seven requests finish in the first 5% of the batch's life and then
idle for the remaining 95%.
</details>

### The generalizing question

**What property of a workload determines how badly static batching wastes?**

<details>
<summary>Answer</summary>

The **variance** in output length — not the average.

Workload 1 had an average of 100 tokens and wasted nothing. Workload 2 had an average of about 101
tokens and wasted 83% of the machine. Same average, completely different outcome.

This matters because it tells you which workloads have a problem:

- **Chat** has enormous output-length variance. Some answers are a word, some are three
  paragraphs. Worst case
- **Classification** produces one token every time. Zero variance, batches perfectly — which is
  another reason, alongside module 2's, that classification workloads suit different tooling
- **Summarization** with a length constraint sits somewhere in between
</details>

> **📌 Coming up**
>
> Keep the 33.9% figure. Lesson 3.2 runs the same workload under a scheduler that fixes this, and
> the comparison is the point of the module.

## Key takeaways

- Serving requests serially wastes memory bandwidth: the weights are re-read for every request
- Batching amortizes the weight read across every request in the batch — this is why it works
- **Static batching runs until its longest member finishes**
- Finished requests hold their slots, computing padding and blocking their own completion
- Waste scales with **output-length variance**, not average length
- Our example workload achieved **33.9% utilization** — the machine idled two-thirds of the time
- The shortest request experienced the longest wait

## What's next

The waste has an obvious shape: a slot becomes free and nothing takes it.

So let something take it.
