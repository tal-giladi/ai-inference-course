# Capstone Project — Deploy and Defend

**Final assessment · LLM Inference and Deployment**

Estimated effort: 3–5 hours, most of which is assembling work you have already done.
Estimated additional cloud spend: $2–5.

---

## What this assesses

> This capstone does **not** test whether you picked the option the instructor had in mind.
>
> It tests whether your engineering decisions are supported by measurements you took.

Two students who choose different engines, different quantization levels, and different deployment
targets can both score full marks. A student who picks exactly what an expert would pick, with no
evidence, will not.

That is not a quirk of the grading. It reflects how this work actually goes: there is no
universally correct configuration, only a defensible choice for a stated situation — and the
defence is the deliverable.

---

## The scenario

**Northwind Logistics** wants an internal document assistant. Staff ask questions about shipping
manifests, contracts, and internal policy documents; a retrieval system supplies relevant document
text as context.

**Traffic**
- ~2,000 requests per weekday
- Concentrated 09:00–17:00 in a single time zone
- Near zero overnight and at weekends

**Request shape**
- Prompts average **600 tokens** (retrieved document context plus the question)
- Outputs average **250 tokens**

**Requirements**
- **p99 end-to-end under 8 seconds**
- **First-token latency under 3 seconds strongly preferred** — the interface streams, and staff
  react badly to a blank screen
- The assistant occasionally performs small calculations from tables in the documents.
  **Wrong numbers are worse than slow answers**
- **Budget: under $400/month, all in**

**Constraints**
- Documents are internal but not regulated. Cloud deployment is permitted
- No fine-tuning is required; a general instruct model is acceptable
- One engineer will maintain this, part-time

---

## Deliverables

### 1. A working endpoint — 20%

Deployed to a target you choose. Reachable. Monitored.

**Submit:**
- The endpoint URL (or a screenshot of a successful request and response if the endpoint has been
  torn down — **tear it down after submitting**)
- A screenshot of your six-panel dashboard from module 8, lesson 8.3, showing real data
- The deployment configuration: instance type, scaling settings, and weight-loading strategy

**Acceptance:** the endpoint answered a real request, and the dashboard panels are populated rather
than empty.

---

### 2. A results table — 25%

Every variant you built in modules 1–5 and every target you deployed to in modules 6–8.

**Submit:** your `results.md`, formatted as a benchmark report.

**Acceptance:**
- Stated workload shape for every measurement
- **Percentiles, not means**
- Full conditions header: model, hardware, precision, engine version, method, date
- Warmup discarded and stated; run counts stated
- Both workload shapes measured where applicable

This is the standard from module 5, lesson 5.1: **a skeptic should be able to reproduce it.**

---

### 3. A cost model — 25%

Dollars per million tokens for your chosen deployment, at three utilization levels, compared
against a commercial API.

**Submit:** a table plus the arithmetic.

**Acceptance:**
- The module 7 formula applied correctly
- **Your own measured throughput** in the denominator, at the scenario's workload shape
- **The utilization figure derived from the scenario's traffic numbers**, with the derivation shown
- A commercial API comparison at current published pricing, dated
- Non-compute line items acknowledged (storage, egress, monitoring)

> The utilization derivation is where most of the marks are. The scenario gives you enough
> information to compute it. Do so.

---

### 4. A decision memo — 30%

One page. Which engine, which quantization level, which deployment target, and why.

**Acceptance:** **every claim points at a number in your results table.**

Address, at minimum:
- Engine choice, and why the alternatives were rejected
- Quantization level, citing **both** the speed measurement and the quality evaluation
- Deployment target, citing the cost model and the traffic pattern
- How your configuration meets — or fails to meet — each stated requirement
- Any conflict between requirements, and how you resolved it

---

## What "defended with numbers" looks like

**Weak:**

> *We chose INT4 on a serverless endpoint because it's fast and cost-effective. Quantization is
> standard practice for production LLM deployments, and serverless minimizes idle spend.*

Nothing there is checkable. It would read identically if the author had measured nothing.

**Strong:**

> *Recommend INT8 on a managed endpoint with a warm minimum of one during business hours.*
>
> *INT8 rather than INT4: INT4 gave 2.9× over FP16 versus INT8's 1.8× (results table, chat shape),
> but scored 4/10 on the reasoning evaluation against INT8's 7/10 (module 4 evaluation). The
> scenario states wrong numbers are worse than slow answers, and the assistant does arithmetic from
> tables, so the reasoning gap is disqualifying.*
>
> *Latency check: INT8's measured TPOT of 41 ms puts a 250-token response at 10.2 s of decode,
> which exceeds the 8 s p99 requirement. INT4 would meet it but fails the quality bar. Resolution:
> move up one instance tier — the g5.2xlarge measurement (results table, row 9) gives TPOT 24 ms,
> putting decode at 6.0 s and TTFT at 1.4 s, meeting both requirements at INT8.*
>
> *Warm minimum of one rather than scale-to-zero: traffic runs 8 hours × 5 days = 40 of 168 weekly
> hours, so utilization is 23.8%. Pure scale-to-zero would give the first user each morning the
> measured 155-second cold start (module 7), badly violating the 3-second TTFT preference. A warm
> minimum during business hours costs $312/month (cost model, row 2), inside the $400 budget.*

The second version cites specific measurements, ties each to a specific requirement from the
scenario, **notices a conflict and resolves it**, and explains why rejected options were rejected.

Note that it changes course mid-argument when the arithmetic does not support the initial instinct.
That is the memo working, not a flaw.

---

## Rubric

| Deliverable | Weight | Full marks | Partial | Fails |
|---|---|---|---|---|
| **Working endpoint** | 20% | Reachable, monitored, six panels populated, config stated | Deployed but monitoring incomplete | Not deployed, or dashboard empty |
| **Results table** | 25% | Complete, correct method, conditions stated, percentiles | Some gaps or missing conditions | Means instead of percentiles; no conditions; unreproducible |
| **Cost model** | 25% | Correct formula, own throughput, utilization derived from scenario, API comparison dated | Formula correct but utilization assumed rather than derived | 100% utilization assumed; vendor throughput used |
| **Decision memo** | 30% | Every claim traceable; conflicts identified and resolved; rejections explained | Mostly evidenced, some unsupported assertions | Plausible-sounding claims with no numbers behind them |

**The single most common way to lose marks** is deliverable 3's utilization: computing cost at 100%
and comparing it against a commercial API. The scenario's traffic figures let you derive the real
utilization, and doing so changes the answer substantially.

---

## Before you start

> **⚠️ Check `results.md` for gaps first.**
>
> Confirm you have:
>
> - [ ] Module 1 CPU baseline (PyTorch FP16)
> - [ ] Module 2 tuned ONNX row
> - [ ] Module 3 vLLM row and saturation curve with marked knee
> - [ ] Module 4 INT8 and INT4 rows **with quality evaluation scores**
> - [ ] Module 5 both workload shapes across all variants
> - [ ] Module 6 GPU container row and readiness gap measurement
> - [ ] Module 7 both endpoint rows **with cold-start measurements**
> - [ ] Module 8 production endpoint row
>
> Re-measuring the module 6–8 rows means re-renting GPUs. Identify gaps now.

**If a measurement is genuinely missing and re-taking it is not practical**, state the gap
explicitly in your submission and say what your recommendation assumes in its absence.

**An acknowledged gap costs you very little. A fabricated number costs you the deliverable** — and
in a real engineering context, it costs considerably more than that.

---

## Submission checklist

- [ ] Endpoint URL or successful request/response screenshot
- [ ] Dashboard screenshot, six panels, populated
- [ ] Deployment configuration stated
- [ ] `results.md` as a formatted benchmark report with full conditions header
- [ ] Cost model table with arithmetic shown and utilization derivation
- [ ] Commercial API pricing, dated
- [ ] One-page decision memo
- [ ] **All cloud resources torn down and billing confirmed stopped**

That last item is graded as part of deliverable 1. Leaving a GPU endpoint running is the wrong way
to finish a course that spent three modules telling you not to.
