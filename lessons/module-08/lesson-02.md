# Lesson 8.2 — Choosing a Cloud

**Module 8: Cloud Deployment and Capstone** · 13 minutes · Cloud account

---

## Introduction

A product comparison would be wrong within a year. Instead, here are five axes that decide real
projects — durable enough to still be useful when the products have changed.

Then three organizations choosing differently, each for a defensible reason.

## Axis 1 — GPU availability and quota

The most practical differentiator, and the least discussed in vendor material.

**Can you get the GPUs you need, in the region you need, at the quota you need?**

This varies by cloud, by region, and by month. High-end accelerators are genuinely scarce; a cloud
that offers a machine type does not guarantee capacity in your region today.

**What to do:** check current availability in your target region before committing, and treat
capacity as a real constraint rather than an assumption. Have a second region and a second instance
family identified.

## Axis 2 — Cold start and scaling behaviour

How long from "scale up" decision to "serving traffic"?

Hyperscaler endpoints are generally **slower to scale than module 7's platforms**, because they are
provisioning heavier infrastructure — a managed instance with networking, IAM, and monitoring
attached, not just a container slot. Whether scale-to-zero is supported at all varies by platform
and by service.

For spiky traffic this can be the deciding axis. A platform that takes five minutes to add capacity
cannot respond to a two-minute spike.

## Axis 3 — Cost model

Per-instance-hour is the norm. **Committed-use discounts** for predictable load are large enough to
change the analysis — often 30–50% for a one- or three-year commitment.

Module 7's formula applies unchanged, and utilization still dominates. But add the line items
people forget:

- **Data egress** — charged per gigabyte leaving the cloud. For token streaming this is usually
  modest, but it is not zero
- **Storage** — model weights in object storage, container images in the registry
- **Load balancers** and networking
- **The monitoring service itself** — metrics ingestion and log retention are billed

> **The GPU line is usually most of the bill, but not all of it.** A cost model that includes only
> compute will underestimate, typically by 10–20%.

## Axis 4 — Lock-in

How much rewriting to leave? Ranked honestly:

| Level | What it looks like | Cost to move |
|---|---|---|
| **Low** | Your own container, standard engine, OpenAI-compatible API | Redo deployment config |
| **Medium** | Platform SDK integration, custom serving handlers, platform-managed artifacts | Rewrite the serving layer |
| **High** | Proprietary model endpoints, platform-native model formats | Re-engineer |

> **You are at the low end, deliberately.**
>
> The container you built in module 6 runs a standard engine behind a standard API. The same image
> deployed to RunPod in module 7 deploys to any hyperscaler here, unchanged.
>
> **Portability was a design goal, not an accident.** It is worth recognizing that you have it,
> because it is the thing you would have quietly given up by taking any platform's convenient
> managed path.

## Axis 5 — What the organization already uses

Usually the real answer.

Identity, networking, compliance posture, billing relationships, and the team's existing expertise
all live in one cloud already. A modest technical advantage elsewhere rarely outweighs the cost of
operating in two clouds.

This is not laziness. Running a second cloud means a second identity model, a second security
review, a second on-call runbook, and a second billing relationship — for one workload. An analysis
that ignores this is naive, not rigorous.

## Three organizations

**1. Already all-in on AWS. Moderate steady traffic.**
→ **SageMaker.** Axis 5 decides it before the others are consulted, and that is correct. Their IAM,
their VPC, their monitoring, their team's knowledge. A 10% price advantage elsewhere does not pay
for a second cloud.

**2. Multi-cloud by policy. Spiky traffic. Portability required.**
→ **Container-based deployment on whichever cloud has capacity**, with the same image everywhere.
Axis 4 is an explicit requirement here, and the module 6 container satisfies it. They give up
platform-specific conveniences and buy the freedom to move.

**3. A research team needing scarce high-end GPUs.**
→ **Whoever has capacity in an acceptable region.** Axis 1 dominates completely. Nothing else
matters if you cannot get the hardware, and this team will happily learn a new console to get eight
GPUs this month rather than four next quarter.

## Practice

### 1. Score a decision

**Organization profile:** a fintech company, entirely on Azure, subject to EU data residency
requirements. Traffic is steady during European business hours and near zero overnight. They need
sub-two-second responses. Their platform team is three people.

Rank the five axes by importance for *this* organization, and recommend an approach.

<details>
<summary>Model answer</summary>

**Ranking:**

1. **Axis 5 (existing cloud) and data residency** — they are on Azure and legally constrained to EU
   regions. This nearly settles it before anything else is considered
2. **Axis 1 (availability)** — do EU Azure regions have the GPU capacity and quota they need? This
   is the thing that could actually block them
3. **Axis 2 (cold start)** — a sub-two-second requirement plus near-zero overnight traffic creates
   tension. Scale-to-zero would violate the latency requirement for the first morning users
4. **Axis 3 (cost)** — business-hours-only traffic means roughly 25–30% utilization; committed-use
   discounts are worth evaluating, but the pattern also suits scaling down overnight
5. **Axis 4 (lock-in)** — least important. They are not leaving Azure

**Recommendation:** Azure ML online endpoint in an EU region, using their own container.
Autoscale down overnight but **keep a warm minimum of 1** rather than scaling to zero, so the
sub-two-second requirement holds for the first users each morning. Check GPU quota in the target EU
region immediately. Evaluate a committed-use discount once traffic is stable, given the predictable
daily pattern.
</details>

### 2. Estimate the full bill

- Instance: **$1.10/hour**, running 12 hours/day
- Traffic: **8 million tokens/day**, mostly outbound
- Storage: **20 GB** of weights and images
- Egress: assume ~4 bytes per output token leaving the cloud
- Monitoring: **$15/month**

Compute the monthly total and identify which non-GPU line items are non-trivial.

<details>
<summary>Answer</summary>

```
Compute:     12 h/day × 30 days × $1.10        = $396.00
Storage:     20 GB × ~$0.02/GB/month           =   $0.40
Egress:      8M tokens/day × 30 × 4 bytes
             = 960 MB/month ≈ 1 GB × ~$0.09    =   $0.09
Monitoring:                                    =  $15.00
                                                 ────────
Total                                          ≈ $411.49
```

**Compute is 96% of the bill.** Storage and egress are genuinely negligible at this scale.
**Monitoring at $15 is the only non-trivial extra** — 3.6% — and it grows with log volume, so a
policy of logging every prompt (see lesson 8.3) could make it much larger.

The lesson: at this scale, **model the compute carefully and treat the rest as a ~5% uplift**. At
much larger token volumes, egress starts to matter, and at high logging volumes, monitoring does.
</details>

### 3. Assess lock-in

Two designs:

**A:** A platform-native serving handler using the cloud's SDK, with the model stored in the
platform's own format.
**B:** Your module 6 container, standard engine, OpenAI-compatible API.

Estimate migration effort for each. What do you give up by choosing B?

<details>
<summary>Answer</summary>

**A — weeks.** The serving handler is written against one platform's SDK and would need rewriting.
The model format may need conversion. Client code that uses platform-specific request shapes needs
updating. Every operational runbook is platform-specific.

**B — days, mostly deployment configuration.** The image is the same. The API is the same, so
clients need only a URL change. You redo the five steps from lesson 8.1 in the new cloud's
vocabulary.

**What you give up by choosing B:**

- Platform-managed optimizations you would otherwise get for free
- Some deeper integrations (managed model registries, built-in A/B traffic splitting, native
  explainability tooling)
- The convenience of not writing a Dockerfile

**Usually worth it** — the portability is real and the conveniences are replaceable. But it is a
genuine trade, and a team with no intention of ever moving might reasonably choose A.
</details>

## Key takeaways

- Five axes: **GPU availability, cold start, cost model, lock-in, and the organization's existing
  cloud**
- **The last one usually decides it**, and that is a legitimate engineering reason
- Availability and quota are real constraints — **per region, per instance family**
- Hyperscalers generally scale more slowly than lighter platforms
- Your portable container is a **low-lock-in design, chosen deliberately**
- The GPU line is most of the bill but not all — budget a ~5% uplift, more if you log heavily

## What's next

A deployed endpoint you cannot see inside is one you cannot operate.

The good news: every metric worth watching is one you have been using since module 1.
