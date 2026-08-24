# Module 8 Quiz — Cloud Deployment

**6 questions · ~20 minutes · Open notes**

This quiz is deliberately shorter than modules 1–7. The capstone is this module's major assessment.

---

## Question 1 — Translation

A deployment is described in AWS terms:

> *Push the image to ECR. Create a SageMaker Model with an execution role. Create an Endpoint
> Config specifying an accelerated instance type. Create the Endpoint. Attach a scaling policy.
> View metrics in CloudWatch.*

Write the equivalent sequence in **Azure ML** vocabulary.

---

## Question 2 — Diagnosis

Name the missing permission for each symptom.

**a)** The endpoint enters a failed state. No container logs exist at all.
**b)** Container logs appear. The container errors while loading the model.
**c)** The service runs and answers requests, but the monitoring dashboard panels are empty.

Then: **why does the order of failure tell you which permission is missing?**

---

## Question 3 — Dashboard interpretation

Diagnose each and prescribe one action.

**a)** TTFT climbing over the last hour. TPOT flat. Queue depth rising steadily.
**b)** Requests/sec flat for two weeks. Tokens/sec up 85%. TPOT up 12%. Queue occasionally 2–4.
**c)** All latencies stable. Error rate 0.01%. GPU utilization 81%. Queue depth 0. Cache at 58%.
**d)** TTFT and TPOT both normal. Error rate spiking to 6%, all timeouts. Queue depth 0.

---

## Question 4 — Alert design

A service must meet **p99 under 4 seconds** and **99.5% success rate**.

Four alerts are proposed. For each, say keep or remove, with a reason.

1. GPU utilization above 75%
2. p99 latency above 4 s, sustained for 5 minutes
3. Any single request exceeding 4 s
4. Error rate above 0.5% over a 10-minute window

Then name one alert that should be added.

---

## Question 5 — Short answer

A team's logging policy: *"Log the full prompt and completion for every request, retained
indefinitely, in the shared application log group."*

**a)** Name three risks.
**b)** Propose a revision that preserves the ability to debug a user complaint.

---

## Question 6 — Planning

Your team needs six GPU instances for a product launch in three weeks.

**a)** What do you check today?
**b)** Why is "we'll provision them the week before" a serious mistake?

---
---

# Answer Key

## Question 1

Push the image to **Azure Container Registry (ACR)**. Create a **Registered Model** referencing that
image, with a **managed identity** granted the necessary permissions. Create an **Online Endpoint**.
Create a **Deployment** under that endpoint specifying an accelerated instance SKU. Configure
**scale settings**. View metrics in **Azure Monitor**.

Full marks require the mapping being correct rather than the exact phrasing. Credit for noting the
structural difference: Azure separates the Online Endpoint from the Deployment beneath it, which is
close to SageMaker's Endpoint/Endpoint Config split, whereas GCP folds them together.

*Tests: LO1 — the pattern is portable; the vocabulary is not.*

## Question 2

**a) Container registry pull permission.** No logs means the container never ran, which means the
image was never retrieved.

**b) Object storage read permission.** The container ran (hence logs) but could not fetch the model
weights from storage.

**c) Metrics and logs write permission.** The workload is healthy; the execution identity cannot
publish observability data. Easy to miss because the service appears fine.

**Why the order tells you:** the three permissions are needed at three **sequential stages of
startup** — pull the image, then read the weights, then emit telemetry. **How far the endpoint got
before failing identifies which stage it could not complete.** No logs at all means it never
reached stage one; logs plus a load error means it cleared stage one and failed stage two.

*Tests: LO1 — least privilege as a diagnostic tool, not just a security practice.*

## Question 3

**a) More traffic than capacity.** TPOT flat means generation is healthy; TTFT climbing with a
rising queue means requests are waiting to *start*. This is queueing, which is a capacity problem.
**Action:** scale out. If already at maximum instances, raise the maximum.

**b) Users are requesting longer outputs.** Flat request rate with an 85% token increase is exactly
why tokens/sec must be tracked separately. You are approaching capacity — TPOT is up and the queue
has begun to move. **Action:** plan capacity against the **token** trend, not the request trend, and
scale before the queue becomes sustained.

**c) Nothing is wrong.** 81% GPU utilization is a healthy busy server. Zero queue, stable latencies,
negligible errors, cache with headroom. **Action: none.** Recognizing a healthy system and not
"optimizing" it is the skill.

**d) Something outside the serving path.** The server's own latency metrics are normal and nothing
is queued, so the model is fine. Timeouts with a healthy server point at the layer in front: a load
balancer, a network path, a client-side timeout that is too aggressive, or a downstream dependency.
**Action:** compare client-measured against server-measured latency — module 5's client/network
signature.

*Tests: LO2 — including a healthy case and a case where the problem is not in the model.*

## Question 4

**1. Remove.** High GPU utilization is a **healthy busy server** — it is what you are paying for.
This fires during normal operation and trains the team to ignore alerts.

**2. Keep.** Directly maps to the stated requirement, and "sustained for 5 minutes" prevents firing
on transient noise.

**3. Remove.** **By definition, 1% of requests exceed a p99 target.** This fires on roughly every
hundredth request, forever. A p99 requirement means some requests are slow — that is what a
percentile means.

**4. Keep.** Maps to the 99.5% success requirement, with a sensible window.

**Add:** queue depth non-zero for 10+ minutes. It is an **early warning** — queue depth moves before
latency degrades, so this fires while you still have time to scale rather than after users have
noticed.

Also acceptable: endpoint health check failing.

*Tests: LO2 — alerting on symptoms users feel, and recognizing two distinct kinds of noisy alert.*

## Question 5

**a) Three risks:**

1. **Compliance.** User content retained indefinitely with no stated purpose likely violates data
   protection obligations and customer contracts. It also creates deletion obligations you now must
   be able to satisfy
2. **Security and access.** Prompts contain whatever users typed — credentials, personal data,
   confidential business information — and the shared application log group means broad access
3. **Cost.** Log ingestion and retention are billed. Full-content logging at volume can make
   observability a material line item

**b) Revision:**

- **Log metadata always:** token counts, TTFT and total latency, model version, error type, and a
  **correlation ID**
- **Log content by sampling** — perhaps 0.1% of requests — with a documented debugging purpose
- **Short retention** on sampled content (e.g. 7 days), separate from metadata retention
- **Separate log group with restricted access** for any content
- **Redaction or opt-out** for sensitive customers

**The correlation ID is what preserves debuggability:** a user complaint can be traced to a specific
request's metadata — its shape, timing, model version, and errors — without needing the content.
That answers most operational questions.

*Tests: LO2 — treating prompts as user data while keeping the system operable.*

## Question 6

**a) Today:**

1. **Current GPU quota** for that specific instance family in that specific region. Quotas are per
   region and per family, and are frequently zero by default
2. **Submit an increase request immediately** if it is below six. This is the long-lead item —
   requests take days, sometimes longer for scarce hardware
3. **Confirm the instance family is offered** in your target region at all. Quota on an unavailable
   type is worthless
4. **Identify a fallback region and a fallback instance family** in case the request is delayed or
   denied
5. **Check actual capacity**, not just quota — a cloud can grant you quota for hardware it cannot
   currently supply

**b)** Because **quota increases are approvals on someone else's timeline**, not a self-service
operation. A denied or delayed request the week before launch leaves no time to change region, change
instance family, or change platform. You would discover a hard blocker at the exact moment you had
no options left.

This is lesson 8.2's axis 1, and it is the constraint that most often surprises teams — precisely
because everything else in a cloud deployment *is* self-service, so people assume this is too.

*Tests: LO3 — the practical constraint that decides real projects.*
