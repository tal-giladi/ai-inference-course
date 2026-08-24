# Module 7 Quiz — Hosted and Rented GPU Deployment

**8 questions · ~30 minutes · Open notes · Calculator required**

---

## Question 1 — Calculation

A GPU instance costs **$2.40/hour** and your measured throughput on it is **1,200 tokens/sec**.

**a)** Compute cost per million tokens at 100% utilization.
**b)** Recompute at 15% utilization.
**c)** State in one sentence why (b) is the number that matters for most deployments.

---

## Question 2 — The full calculation

Same instance: **$2.40/hour**, **1,200 tokens/sec** measured.

Your service handles **5,000 requests/day**, averaging **350 output tokens** each.

**a)** How many tokens per day?
**b)** How many seconds of actual compute per day?
**c)** What is your utilization if you run this instance continuously?
**d)** What is your effective cost per million tokens?
**e)** A commercial API charges **$0.30 per million tokens**. What do you recommend, and by what
factor?

---

## Question 3 — Multiple choice

Which term has the largest effect on effective cost per million tokens for a typical low-volume
self-hosted deployment?

- **A.** The hourly instance rate
- **B.** The measured throughput
- **C.** The utilization
- **D.** The model's parameter count

---

## Question 4 — Scenario

Pod or serverless? Give the utilization estimate that decides each.

**a)** A batch pipeline running 6 hours nightly at full load.
**b)** An internal tool receiving roughly 80 requests scattered evenly across each working day.
**c)** A public API averaging 15 requests/second continuously.

---

## Question 5 — Cold start decomposition

Your serverless deployment reports:

```
container pull    60 s
weight load      120 s
engine warmup     25 s
                 ─────
total            205 s
```

The model is currently FP16 and the image uses a `devel` CUDA base.

**a)** Rank your three mitigations by expected effect.
**b)** Estimate the total after applying all three.
**c)** Which module taught you the highest-impact fix, and what was it originally taught as?

---

## Question 6 — Calculation and interpretation

Two services, each receiving **300 requests/day**, with a **5-minute idle timeout** and a
**180-second cold start**.

- **Service X:** all 300 requests arrive between 14:00 and 15:00.
- **Service Y:** requests arrive evenly, one roughly every 4.8 minutes, around the clock.

**a)** Roughly what fraction of users hits a cold start in each?
**b)** Explain the difference.
**c)** What would you change for the worse of the two?

---

## Question 7 — Short answer

A colleague benchmarks your new cloud endpoint and reports:

> *"TTFT went from 0.9 s locally to 1.3 s on the endpoint. The cloud deployment is slower at
> prefill."*

What is wrong with this conclusion?

---

## Question 8 — Judgment

For each organization, place the deployment on the spectrum and name the deciding factor.

**a)** A two-person startup, 300 requests/day, no infrastructure experience, needs to ship in a
week.
**b)** A company spending $18,000/month on a commercial API, steady high traffic, six-person
platform team.
**c)** A legal practice processing client documents under confidentiality obligations, moderate
steady volume.

---
---

# Answer Key

## Question 1

**a)**
```
tokens/hour = 1,200 × 3,600 = 4,320,000
$/M = 2.40 ÷ 4.32 = $0.556
```

**b)**
```
$0.556 ÷ 0.15 = $3.70 per million tokens
```

**c)** Because a dedicated instance serving anything less than saturating traffic idles most of the
time, and **you pay for every hour the instance exists, not the hours it works.** The 100% figure
describes a machine nobody actually has.

*Tests: LO3 — the formula and the correction.*

## Question 2

**a)** `5,000 × 350 = 1,750,000 tokens/day`

**b)** `1,750,000 ÷ 1,200 = 1,458 seconds ≈ 24.3 minutes of compute per day`

**c)** `1,458 ÷ 86,400 = 1.69% utilization`

**d)** `$0.556 ÷ 0.0169 = $32.90 per million tokens`

**e)** **Do not self-host on a dedicated instance.** The commercial API at $0.30/M is roughly
**110× cheaper** for this workload.

Better self-hosted options exist — serverless, which bills per second and is largely insensitive to
utilization, would be far more competitive. But a dedicated pod at 1.7% utilization is
indefensible on cost grounds alone.

Full marks require the recommendation and the factor. Credit for noting that serverless changes the
analysis, and for noting that non-cost factors (data residency, a required fine-tune) could still
justify self-hosting despite the arithmetic.

*Tests: LO3 — the complete build-versus-buy analysis, end to end. This is the module's central
skill.*

## Question 3 — **C. The utilization**

The hourly rate and throughput set the 100% baseline. Utilization then **divides** it, and for
typical deployments it ranges from a few percent to perhaps 40% — a swing of more than an order of
magnitude. No realistic variation in hourly rate or throughput moves the answer that much.

Question 2 demonstrates it: a base cost of $0.556 became $32.90 through utilization alone.

*Tests: LO3 — the module's key insight, stated as a comparison.*

## Question 4

**a) Pod.** Six hours of full load out of 24 is **25% utilization**, and crucially those six hours
are *saturated* — the machine is fully busy while it runs. A pod's cheaper hourly rate wins, and you
can create it before the run and destroy it after, pushing effective utilization near 100%.

**b) Serverless.** Eighty requests across a working day is negligible compute — well under 1%
utilization. A pod would idle almost continuously. **Caveat:** evenly scattered requests mean cold
starts for nearly everyone (see question 6), so pair this with a longer idle timeout or a warm pool.

**c) Pod.** Fifteen requests/second is continuous load approaching 100% utilization. Serverless
would charge a per-second premium for compute you are using every second anyway. This is the pod's
best case.

*Tests: LO2 — the choice, driven by utilization rather than hourly rate.*

## Question 5

**a) Ranked:**

1. **Quantize the weights** (120 s → ~30 s). INT4 makes the model ~4× smaller, so load time should
   fall roughly proportionally. **Saves ~90 s** — the largest single win
2. **Shrink the image** (60 s → ~25 s). Switch from `devel` to `runtime` CUDA base, clean package
   caches. Also enable platform image caching if available, which could reduce this to near zero on
   subsequent cold starts. **Saves ~35 s**
3. **Reduce engine warmup** (25 s → ~15 s). Lower the graph optimization level. **Saves ~10 s** —
   smallest, and the trade is slower steady-state inference

**b)** Roughly **70 s**, down from 205 s — about a **3× improvement**.

**c) Module 4 taught quantization**, originally as a **decode speed and memory technique**. Here it
is a cold-start fix, because weight load time scales with weight size.

This convergence is the point: three modules taught for three separate reasons all supply
mitigations for one operational problem.

*Tests: LO4 — decomposition, ranking, and recognizing the cross-module connection.*

## Question 6

**a)**

- **Service X (bursty):** 300 requests in one hour is one every 12 seconds — well inside the
  5-minute timeout. Only the **first** request finds a cold worker. Roughly **0.3%** of users
- **Service Y (spread):** one request every 4.8 minutes is just inside the 5-minute timeout — this
  is genuinely marginal. In practice, jitter means many requests arrive after the timeout expires.
  Somewhere between **30% and 100%** of users, and unpredictably so

**b)** Identical daily volume. The difference is entirely **traffic shape** — whether the gap
between requests is shorter or longer than the idle timeout. Bursty traffic keeps a worker warm for
everyone after the first; spread traffic lets it expire between nearly every request.

Service Y is also the worse case operationally because it is *marginal* — sitting right at the
timeout boundary means behaviour is erratic and hard to reason about.

**c) For Service Y:**

- **Extend the idle timeout** past the inter-request gap — 10 minutes would make it reliably warm
  and costs one extra warm interval per gap
- **Or keep a warm pool of one**, and then compare that cost against a small pod, since a
  permanently warm worker is functionally a pod

Full marks require identifying that Service Y sits at the boundary, which is what makes it
unpredictable.

*Tests: LO4 — traffic shape versus volume.*

## Question 7

**The remote measurement includes network latency and the local one does not.**

A round trip to a cloud region can be 50–200 ms before the model does anything. If the round trip
is 300 ms, the endpoint's actual prefill is around 1.0 s — comparable to local, possibly better,
since the cloud instance likely has a faster processor.

**What is missing:** the deployment region, the network round-trip time, and whether the workload
shape was identical. This is precisely the unstated-conditions error from module 5, lesson 5.1.

Credit for noting that **TPOT is a fairer remote comparison** than TTFT, since it measures gaps
between streamed tokens rather than including the initial round trip.

*Tests: LO3 and module 5's discipline — a plausible conclusion from an unfair comparison.*

## Question 8

**a) Commercial API.** Deciding factor: **no infrastructure experience and a one-week deadline.**
Three hundred requests/day is negligible volume that cannot justify any dedicated capacity, and the
team has neither the time nor the skills. Ship, learn what the traffic actually is, revisit later.

**b) Self-hosted or rented pods — worth serious investigation.** Deciding factor: **$18,000/month
at steady high traffic.** That volume means high utilization, which is where self-hosting is
efficient, and the spend is large enough to fund both hardware and the team's time. The six-person
platform team can absorb the operational load. Run the module 7 arithmetic at their actual
utilization to confirm.

**c) Self-hosted, or a private endpoint with contractual guarantees.** Deciding factor:
**confidentiality obligations, not cost.** The analysis starts with what is contractually and
legally permitted; price enters only among the options that clear that bar.

*Tests: LO1's framework — including the case where the answer is not to self-host, and the case
where cost is not the deciding factor.*
