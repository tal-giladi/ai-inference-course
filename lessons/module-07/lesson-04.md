# Lesson 7.4 — Lab: Two Landlords

**Module 7: Hosted and Rented GPU Deployment** · 15 minutes · Hugging Face

---

## Introduction

This is the most valuable arithmetic in the course.

Every engineer deploying an LLM eventually gets asked "should we self-host or use an API?" The
honest answer requires numbers most people never compute, and the comparison most people *do*
compute is wrong in a specific, predictable way.

By the end of this lab you can answer that question for any deployment in about five minutes, and
you will know which term dominates.

## The formula

> **📐 Cost per million tokens**
>
> ```
>                         hourly rate
> $ per million tokens = ───────────────────────  ×  1,000,000
>                        tokens/sec  ×  3,600
> ```

Worked example. A GPU at **$1.20/hour** producing **800 tokens/sec**:

```
tokens per hour = 800 × 3,600 = 2,880,000
$ per million   = 1.20 ÷ 2.88 = $0.42
```

Forty-two cents per million tokens. That looks excellent next to commercial API pricing.

**It is also wrong**, because it assumes the GPU produces 800 tokens/sec every second of every
hour you pay for.

## The correction that changes everything

> **📐 Effective cost**
>
> ```
> effective $/M tokens  =  $/M tokens  ÷  utilization
> ```

Same GPU, same throughput, different utilization:

| Utilization | Effective $/M tokens |
|---|---|
| 100% | $0.42 |
| 50% | $0.83 |
| 25% | $1.67 |
| **10%** | **$4.17** |
| 5% | $8.33 |

The hardware did not change. The throughput did not change. **The cost per useful token grew
tenfold**, because you rented 3,600 seconds per hour and used 360 of them.

> **⚠️ Most self-hosting cost comparisons are wrong, and this is why**
>
> They compute the 100% number and compare it against a commercial API's list price. A dedicated
> instance serving modest traffic achieves nothing close to 100% — 10–25% is typical for a service
> that is not saturated.
>
> A comparison that ignores utilization will recommend self-hosting in cases where it is several
> times **more** expensive than buying tokens.
>
> **When someone asks you whether to self-host, this is the correction to make first.**

## The second thing people get wrong

**The throughput in the denominator must be measured, not quoted.**

It depends on the workload shape, which module 5 established changes everything. Cost per million
tokens for a chat workload and a summarization workload on identical hardware are **different
numbers**, because the hardware produces different token rates for each.

A vendor's throughput figure was measured on a workload chosen to look good. Yours must be measured
on the workload you will actually run — which is why lesson 5.4 built a harness that records its
conditions.

## Exercise 1 — Deploy

**Required — Hugging Face Inference Endpoint.** Deploy your module 6 GPU image, pointed at the AWQ
weights you pushed to the Hub in lesson 6.4.

- Instance: smallest GPU tier your sizing arithmetic supports
- **Minimum replicas 0**, 15-minute scale-to-zero timeout — you need this for exercise 3
- Security: Protected
- Note the region

Confirm it answers a request.

**Optional — RunPod serverless.** If you have a RunPod account with credit, deploy the same image
there and carry it through the remaining exercises as a fourth row. It requires a separate account
and payment method, so it is not required.

> **You can complete every exercise, including the cost comparison and both recommendations, with
> the Hugging Face endpoint alone.** RunPod adds a data point about a different pricing model
> (per-second versus per-hour); it does not change the method or the conclusions.
>
> Where an exercise below says "for each deployment," apply it to whichever you have.

## Exercise 2 — Benchmark both

Run the module 5 harness against both endpoints, using the same two workload shapes from lesson
5.4.

Record TTFT, TPOT, throughput, and percentiles.

> **⚠️ These numbers include network latency**
>
> Your local measurements did not have a network in them. A remote endpoint's TTFT includes the
> round trip to wherever you deployed it — potentially 50–200 ms before the model does anything.
>
> **Record the region you deployed to.** Comparing a remote TTFT against a local one without
> accounting for the network is exactly the unstated-conditions error module 5 warned about, and
> you would wrongly conclude the endpoint is slower than your laptop at prefill.
>
> TPOT is much less affected — it measures the gap between streamed tokens, which is dominated by
> generation rather than round trips.

## Exercise 3 — Measure cold starts

**On the Hugging Face endpoint**, whose scale-to-zero gives you a genuine cold start to measure —
this is exactly why exercise 1 set minimum replicas to 0.

Following lesson 7.3's procedure:

1. Idle past the timeout
2. Measure first-request latency
3. Immediately measure a warm request
4. Repeat three times

```
cold start (median):  ______ s
warm request:         ______ s
the difference:       ______ s
```

Get the component breakdown from the platform logs if available:

```
container pull:  ______ s
weight load:     ______ s
engine warmup:   ______ s
```

Then, using lesson 7.3's practice: **which component would you attack first, and what would you
expect to gain?**

## Exercise 4 — Build the cost table

Four rows, three utilization levels, each row using **its own measured throughput**.

| Option | $/hour | Measured tok/s | $/M @ 100% | $/M @ 25% | $/M @ 5% |
|---|---|---|---|---|---|
| Self-managed pod (module 6) | | | | | |
| HF endpoint, always-on | | | | | |
| RunPod serverless | per-second | | *(see note)* | | |
| Commercial API | list price | n/a | *(fixed)* | *(fixed)* | *(fixed)* |

Two rows behave differently and that is the point:

**Serverless** is largely **insensitive to utilization** — you pay per second of execution, so
idle hours cost nothing. Its column values barely change across the three utilization levels. That
insensitivity is its entire value proposition, and the table makes it visible.

**The commercial API** has a fixed price per token regardless of your utilization. It is the
**benchmark self-hosting must beat at *your* utilization**, not at 100%.

Record the date you looked up each price.

## Exercise 5 — Answer the two questions

Using your own table:

**a) Which option would you choose for 100 requests/day?**

**b) Which for 100 requests/second?**

Write two or three sentences for each, citing the specific rows that decide it.

> **These must be different answers.**
>
> If you reached the same conclusion for both, you have either made an arithmetic error or applied
> the same utilization figure to both — which is the mistake this entire lesson exists to prevent.

<details>
<summary>What the reasoning should look like</summary>

**100 requests/day.** Assume 400 tokens each: 40,000 tokens/day, or ~1.2M tokens/month. At a pod's
800 tok/s, that is about 50 seconds of actual compute per day — utilization around **0.06%**. The
$/M at that utilization is astronomical. Serverless or a commercial API is obviously correct, and
between them the deciding factors are cold-start tolerance and whether you need your own model.

**100 requests/second.** At 400 tokens each, that is 40,000 tokens/sec of demand — far beyond one
GPU, so you need several, and they will be **saturated**. Utilization approaches 100%, which is
where dedicated capacity is at its most efficient and where the markup on managed platforms
becomes material. Pods or self-hosted, sized from your saturation curve.

**The crossover** is where your traffic keeps a GPU busy enough that its hourly cost divided by
useful tokens beats the per-token price of buying them. Your table shows you roughly where that
is.
</details>

## Exercise 6 — Stop the billing

> **💰 Required. This module creates the most billable resources of any in the course, and one of
> them looks idle while billing.**

**If you are continuing to module 8 soon — pause:**

- [ ] Hugging Face endpoint → **Pause**. Confirm the state reads *Paused*, not *Running*
- [ ] RunPod (if used): stop the serverless deployment; **destroy** any persistent pod
- [ ] **Settings → Billing** — confirm charges have stopped

Pausing preserves the whole configuration, so module 8 can resume the same endpoint in a couple of
minutes rather than rebuilding it.

**If you are finished with the course — delete:**

- [ ] Hugging Face endpoint → **Settings → Delete endpoint**
- [ ] Confirm it no longer appears in your endpoint list
- [ ] RunPod (if used): delete the deployment, destroy pods, delete orphaned network volumes
- [ ] Colab: **Runtime → Disconnect and delete runtime**
- [ ] Check each platform's billing page

> An endpoint with minimum replicas above zero bills continuously and shows no activity. It looks
> like nothing is happening because nothing is happening — you are paying for a GPU to idle.
>
> **Pausing takes one click and does not depend on your scaling configuration being correct.** That
> is why it is the habit to build, rather than relying on scale-to-zero to save you.

## Key takeaways

- **`$/M tokens = hourly rate ÷ (tokens/sec × 3,600) × 1,000,000`**
- **Divide by utilization**, and utilization dominates the result far more than the hourly rate
- Most self-hosting comparisons are wrong because they assume 100% utilization
- **Throughput must be your measurement, at your workload shape** — not a vendor's figure
- Serverless trades a per-second premium for **insensitivity to utilization**
- The commercial API's fixed price is the bar to beat **at your utilization**
- Remote measurements include network latency; record the region
- Low volume and high volume have genuinely different right answers
- **Delete everything and confirm**

## What's next

These platforms handle the infrastructure and, in exchange, limit what you can change.

Module 8 goes where most production LLM systems actually live — the hyperscalers — where you get
the control back along with the responsibility, the identity management, and the obligation to make
the thing observable.
