# Lesson 1.3 — The Four Numbers

**Module 1: Inference Fundamentals and Metrics** · 10 minutes · CPU

---

## Introduction

Someone asks you: is the model fast?

There is no honest one-number answer. There are four numbers, they measure different things, and
two of them can move in opposite directions while the system gets better for one group of people
and worse for another.

This lesson introduces the four measurements used for the remaining seven modules. Every
optimization you make from here is an attempt to move one of them, and every claim you make about
your deployment will be phrased in them.

## The four numbers

| Metric | What it measures | Phase | What the user feels |
|---|---|---|---|
| **TTFT** — time to first token | Request sent → first token appears | Prefill | How long the screen sits blank |
| **TPOT** — time per output token | Average gap between tokens after the first | Decode | How fast the text streams |
| **Throughput** | Total tokens/sec across all concurrent requests | Both | Nothing — this is the operator's metric |
| **Latency percentiles** | p50 / p90 / p99 of end-to-end request time | Both | Whether it is reliably fast or occasionally awful |

Notice something about the first two: **TTFT and TPOT are the two phases from lesson 1.1, with a
stopwatch on each.** They are not four unrelated numbers. TTFT is prefill's score, TPOT is
decode's score, and this is exactly why the previous lesson came first.

That mapping is useful diagnostically. If TTFT is bad, look at prefill: prompt length, compute,
queueing. If TPOT is bad, look at decode: memory bandwidth, model size, contention. A single
combined "latency" number cannot tell you which, and so cannot tell you what to fix.

## Throughput serves someone else

TTFT and TPOT describe one user's experience. **Throughput** describes the machine's total output
across everyone using it.

Nobody feels throughput. But throughput is what divides into the hourly bill, so it is the number
the person paying cares about. In module 7 you will compute cost per million tokens, and
throughput sits in the denominator of that formula. Higher throughput, cheaper service.

Here is the tension you need to carry through the whole course:

> **Throughput and latency pull against each other.**
>
> You buy throughput by processing more requests together. Processing more requests together
> means each individual request shares the machine with more neighbours, so each one takes
> longer.

There is no configuration that maximizes both. Any product that claims otherwise is quoting one
of them and hoping you do not ask about the other. In module 3 you will watch these two numbers
move in opposite directions on your own machine, and in module 7 you will put a price on the
trade.

The practical consequence: **you choose a point on that curve deliberately, based on what your
product needs.** An interactive chat product picks low latency. An overnight batch job picks high
throughput. Neither choice is wrong.

## Why percentiles, not averages

Here are ten request latencies from a real service, in seconds:

```
0.9  1.0  1.0  1.1  1.1  1.2  1.2  1.3  1.4  9.0
```

Compute the summary statistics:

- **Mean:** 1.92 s
- **p50 (median):** 1.15 s
- **p90:** 1.40 s
- **p99:** ~9.0 s

Look at the mean. **1.92 seconds describes no request that actually happened.** It is nearly
double what a typical user experienced, and nearly five times faster than what the unluckiest user
experienced. It is a number that exists only in the spreadsheet.

The percentiles tell you what happened. p50 says the normal experience is about 1.15 seconds. p99
says the worst experience is about 9 seconds. Both are true, both matter, and the gap between them
is itself a finding — it says something intermittent is going wrong.

> **⚠️ Common mistake: reporting a mean latency**
>
> An average hides exactly the failures users notice. At 1,000 requests per day, a p99 of 9
> seconds is ten frustrated users every single day. That is not a rounding error; it is your
> support queue.

From here on, every latency in this course is reported as p50, p90, and p99. When you see a bare
average in a vendor benchmark, assume the tail is bad enough to hide.

## Reading a real measurement

Here is what a properly reported single request looks like:

```
prompt: 512 tokens, output: 128 tokens

TTFT         1.84 s
TPOT         0.094 s
total        13.7 s
throughput   9.3 tokens/sec   (this request, decode only)
```

Walk the arithmetic:

- **TTFT** is 1.84 s. That is prefill: reading 512 tokens.
- **Total** is 13.7 s. So decode took `13.7 − 1.84 = 11.86 s`.
- **TPOT** is decode time divided by the number of tokens *after* the first:
  `11.86 ÷ 127 = 0.094 s`.
- **Throughput** for this request is `1 ÷ 0.094 = 10.6`... except we reported 9.3, because this
  figure counts all 128 output tokens over the full 13.7 seconds. Both conventions exist. State
  which one you used.

> **⚠️ Common mistake: the TPOT off-by-one**
>
> TPOT is `decode time ÷ (output tokens − 1)`, not `÷ output tokens`. The first token is not
> produced during decode — it comes out of prefill. Dividing by 128 instead of 127 is a small
> error here and a large one on short outputs. This is the single most common mistake in this
> module.

Notice also how much the report carries besides the numbers: prompt length, output length, and
which convention was used for throughput. Without those, the numbers cannot be compared to
anything. Module 5 turns this into a rule.

## Practice

### 1. Compute percentiles by hand

Twenty request latencies, in seconds:

```
1.2  1.3  1.1  1.4  1.2  1.5  1.3  1.2  1.6  1.3
1.4  1.2  1.3  7.8  1.4  1.3  1.5  1.2  1.4  2.1
```

Sort them, then read off p50, p90, and p99. Do this manually — no library. It takes two minutes
and you will never again wonder what a percentile actually is.

<details>
<summary>Answer</summary>

Sorted:
```
1.1  1.2  1.2  1.2  1.2  1.2  1.3  1.3  1.3  1.3
1.3  1.4  1.4  1.4  1.4  1.5  1.5  1.6  2.1  7.8
```

- **p50** — the halfway point, between the 10th and 11th values: **1.3 s**
- **p90** — 90% of the way through 20 values, the 18th: **1.6 s**
- **p99** — with only 20 samples, this is effectively the maximum: **7.8 s**

Note the last point. **You cannot measure a p99 meaningfully with 20 samples.** You need hundreds
of requests before a p99 means anything. This is why module 5 insists on run counts.
</details>

### 2. The judgment question

Your service reports **p50 = 1.1 s** and **p99 = 9 s**. Your boss asks: "Is it fast?"

What do you say?

<details>
<summary>Answer</summary>

Neither number alone answers the question, and the honest response says so.

The typical user gets a 1.1-second response, which is good. One in a hundred waits nine seconds,
which is bad. Whether that is acceptable is a **product decision**, not an engineering one — it
depends on what the feature is and what users expect.

What you can add as an engineer: a p50/p99 gap that large means something intermittent is
happening — queueing, a cold cache, or a small number of unusually shaped requests. That is worth
investigating, and it is a more useful contribution than either reporting a better-sounding
average or asserting that the service is fine.
</details>

> **📌 Coming up**
>
> In module 5 you will formalize all of this into a benchmark you would be willing to defend in
> front of someone who disagrees with your conclusion. For now, the four numbers and the habit of
> reporting percentiles are enough.

## Key takeaways

- **TTFT** measures prefill; **TPOT** measures decode. Together they explain the user's experience
- **Throughput** is the operator's metric — it divides into the bill
- Throughput and latency trade against each other; pick a point on the curve deliberately
- Report **p50, p90, and p99**. An average hides the tail, and the tail is what people complain
  about
- **TPOT divides by output tokens minus one**
- You need hundreds of samples before a p99 means anything
- A number without its conditions — prompt length, output length, hardware — cannot be compared to
  anything

## What's next

Enough theory. Open a terminal, run this model on your own machine, and find out what it actually
does — including whether the bandwidth ceiling you calculated in lesson 1.2 holds up.
