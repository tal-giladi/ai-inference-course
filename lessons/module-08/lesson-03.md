# Lesson 8.3 — Observability for Inference

**Module 8: Cloud Deployment and Capstone** · 12 minutes · Cloud account

---

## Introduction

You have deployed something. Now you need to be able to answer, at three in the morning, the
question "what is wrong with it?"

The good news: every metric that matters is one you have already been using. This lesson specializes
the four golden signals for inference, specifies the dashboard, and covers the two things people
get wrong — logging prompts, and alerting on the wrong thing.

## The four golden signals, specialized

| Signal | Generic form | For inference | First seen |
|---|---|---|---|
| **Latency** | Request duration | **TTFT and TPOT separately**, at p50/p90/p99 | Module 1 |
| **Traffic** | Requests/sec | **Requests/sec *and* tokens/sec** | Module 1 |
| **Errors** | Error rate | HTTP errors, plus timeouts, OOM, truncated generations | Module 6 |
| **Saturation** | Utilization | **GPU utilization, KV cache utilization, queue depth** | Modules 3, 5 |

Three of those rows have something specific to say.

### Why TTFT and TPOT must be separate

A single latency metric conflates prefill and decode, and they fail differently:

- **TTFT rises, TPOT steady** → prompts got longer, or requests are queueing before service starts
- **TPOT rises, TTFT steady** → the machine is contended, throttled, or sharing bandwidth with more
  sequences than before

One combined number cannot distinguish those, and **they need different responses**. Module 1
insisted on measuring them separately; this is where that pays operational dividends.

### Why both requests/sec and tokens/sec

**Requests/sec can hold perfectly steady while your load doubles.**

Users start asking for longer answers. Same request count, twice the tokens, twice the compute,
twice the cost. Your request-rate graph is flat and your GPU is on fire.

**Capacity is consumed in tokens.** Only tokens/sec reveals this.

### The inference-specific saturation metrics

- **KV cache utilization** — approaching 100% means memory capacity is limiting concurrency. This
  is module 5's bottleneck table, on a dashboard
- **Queue depth** — sustained non-zero means you are past module 5's knee. **The single best early
  warning of overload**
- **GPU utilization** — high with low throughput suggests inefficiency; low with a deep queue points
  at a memory or client bottleneck

## Logging

Log per request:

- Token counts in and out
- Latency components — TTFT and total
- Model version
- A correlation ID, so a user complaint can be traced to a specific request

> **⚠️ Prompts and completions are user data**
>
> Logging them wholesale creates a compliance liability. In many jurisdictions and under many
> customer contracts it is prohibited outright, and under others it triggers retention,
> access-control, and deletion obligations you now have to satisfy.
>
> **Log metadata by default. Log content only deliberately** — with a stated purpose, a retention
> limit, access controls, and ideally sampling rather than capturing everything.
>
> The engineering instinct is to log everything because it helps debugging. The correct instinct is
> that prompts may contain anything a user typed, including things they should not have typed.

There is a cost dimension too: log ingestion and retention are billed, and full prompt logging at
volume can make the monitoring line item substantial — which lesson 8.2's cost exercise hinted at.

## Alerting

**Alert on symptoms users feel, not on internal counters.**

Good alerts:

- p99 latency above your stated requirement, sustained
- Error rate above threshold, sustained
- Queue depth non-zero for a sustained window
- Endpoint reporting unhealthy

> **⚠️ Do not alert on GPU utilization being high**
>
> High GPU utilization is a **healthy busy server**. It is what you are paying for.
>
> An alert that fires whenever the service is working is the classic noisy alert. It trains the
> team to ignore the dashboard, and then the real alert gets ignored too.

Note the word **sustained** in every good alert above. A single slow request is noise. A p99 above
threshold for five minutes is a signal.

## The dashboard

Six panels. Build exactly these — the capstone asks for a screenshot, and specifying them makes
submissions comparable.

| # | Panel | Visualization | What normal looks like |
|---|---|---|---|
| 1 | TTFT p50/p90/p99 | Time series, three lines | Flat, p99 within ~2× of p50 |
| 2 | TPOT p50/p90/p99 | Time series, three lines | Very flat — TPOT should be stable |
| 3 | Requests/sec and tokens/sec | Time series, shared axes | Correlated; divergence is a finding |
| 4 | Error rate by type | Stacked area | Near zero |
| 5 | GPU utilization and KV cache utilization | Time series | GPU high when busy; cache below ~85% |
| 6 | Queue depth | Time series | **Zero, or briefly non-zero** |

Panel 6 is the one to look at first during an incident. Queue depth is the cleanest single
indicator that demand exceeds capacity, and it moves before latency does.

## Three incidents, read from the dashboard

### Incident 1

**TTFT climbing. TPOT flat. Queue depth rising.**

<details>
<summary>Diagnosis and action</summary>

**More traffic than capacity.**

TPOT flat means generation itself is healthy — the machine is working at its normal rate per token.
TTFT climbing with a rising queue means requests are waiting to *start*, not running slowly. That
is a queueing problem, which is a capacity problem.

**Action:** scale out. If you are already at maximum instances, that maximum is too low for current
demand.
</details>

### Incident 2

**TPOT doubled. Traffic unchanged. GPU utilization normal.**

<details>
<summary>Diagnosis and action</summary>

**Something else is contending, or the instance is throttled.**

Traffic unchanged rules out load. TPOT doubling means each token takes twice as long to produce —
this is a memory-bandwidth symptom (module 5, lesson 5.3), and bandwidth is being shared with
something.

**Action:** check whether the instance type changed during a deploy, check for a noisy neighbour on
shared infrastructure, and check whether thermal or power throttling is in play. Compare against
your module 5 baseline for this instance type — you have one, which is exactly why you built it.
</details>

### Incident 3

**Error rate rising. KV cache at 100%. Queue depth deep.**

<details>
<summary>Diagnosis and action</summary>

**Memory capacity exhausted.** The scheduler cannot allocate cache blocks for new sequences, so
requests are being rejected rather than queued indefinitely.

**Immediate action:** reduce max concurrent sequences or max model length so the server degrades
gracefully instead of erroring, or scale out.

**The real fix:** quantize. Module 4's technique frees memory that becomes KV cache that becomes
capacity — it would have prevented this.

> This is the course converging: a module 8 dashboard reading whose best answer is a module 4
> technique. That is what the modules were building toward.
</details>

## Practice

### 1. Read a dashboard

Diagnose each and prescribe an action.

**a)** Requests/sec flat all week. Tokens/sec up 90%. TPOT up 15%. Queue depth occasionally 2–3.

**b)** All latencies stable. Error rate 0.02%. GPU utilization 78%. Queue depth 0. Cache at 60%.

**c)** TTFT normal. TPOT normal. Error rate spiking to 8%. Errors are all timeouts. Queue depth 0.

<details>
<summary>Answers</summary>

**a) Users are asking for longer outputs.** Flat request rate with a 90% token increase is exactly
the case that makes tokens/sec necessary. You are approaching capacity — TPOT is up and the queue
is starting to move. **Action:** plan capacity against the token trend, not the request trend, and
scale before the queue becomes sustained.

**b) Nothing is wrong.** 78% GPU utilization is a healthy busy server. Zero queue, stable
latencies, negligible errors, cache with headroom. **Action: none.** Recognizing this and not
"optimizing" it is the skill — the same one from module 5, lesson 5.3, case 2.

**c) Something outside the serving path.** The server's own latency metrics are normal and nothing
is queued, so the model is fine. Timeouts with a healthy server point at the layer in front: a load
balancer, a network path, a client-side timeout that is too aggressive, or a downstream dependency.
**Action:** compare client-measured against server-measured latency — module 5's client/network
bottleneck signature.
</details>

### 2. Design alerts

**Requirement:** p99 under 5 seconds, 99.5% success rate.

Specify your alert conditions. Then identify which of these four proposed alerts would be noisy and
should be removed:

1. GPU utilization above 80%
2. p99 latency above 5 s for 5 consecutive minutes
3. Any single request exceeding 5 s
4. Error rate above 0.5% over a 10-minute window

<details>
<summary>Answer</summary>

**Keep 2 and 4.** Both are sustained, both map directly to the stated requirement.

**Remove 1.** High GPU utilization is a healthy busy server. This fires constantly during normal
operation and trains everyone to ignore alerts.

**Remove 3.** By definition, 1% of requests exceed your p99 target. This alert fires on every
hundredth request forever. **A p99 requirement means some requests are slow — that is what a
percentile is.**

**Add:** endpoint health check failing, and queue depth non-zero for 10+ minutes as an early
warning that fires before latency degrades.
</details>

### 3. Fix a logging policy

*"We log the full prompt and completion for every request, retained indefinitely, in the same log
group as our application logs, accessible to the whole engineering team."*

Identify the risks and propose a revision that preserves debuggability.

<details>
<summary>Answer</summary>

**Risks:**

- **Compliance.** User content retained indefinitely with no stated purpose likely violates data
  protection obligations and probably several customer contracts
- **Access.** Whole-team access to user prompts is far broader than necessary
- **Security.** Prompts contain whatever users typed — credentials, personal data, confidential
  business information
- **Cost.** Full-content logging at volume makes log ingestion a material line item

**Revision:**

- Log **metadata always**: token counts, latency components, model version, correlation ID, error
  type
- Log **content by sampling** — perhaps 0.1% of requests — with a documented debugging purpose
- Set a **short retention** on sampled content, e.g. 7 days, separate from metadata retention
- Put content in a **separate log group with restricted access**
- Provide a **redaction or opt-out** path for sensitive customers
- Ensure the correlation ID lets you trace a complaint to a request **without** needing the content
  — this is what preserves debuggability
</details>

## Key takeaways

- Four golden signals, each with an inference-specific form you already know
- **TTFT and TPOT must be tracked separately** — they indicate different problems
- **Track tokens/sec as well as requests/sec.** Capacity is consumed in tokens
- **KV cache utilization and queue depth** are the inference-specific saturation metrics
- Queue depth moves before latency does — it is your earliest warning
- **Log metadata freely, content deliberately.** Prompts are user data
- **Alert on what users feel, never on utilization alone**, and always require the condition to be
  sustained

## What's next

Deploy it, instrument it, and measure it against every number you have collected since module 1.
