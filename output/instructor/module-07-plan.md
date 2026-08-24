# Module 7 — Hosted and Rented GPU Deployment

**Module plan — Phase 2 (Module Architecture)**

**Duration:** 50 minutes | **Hardware:** Hugging Face Inference Endpoints | **Prerequisites:** Module 6

---

## Module Purpose

Module 6 put the model on a machine the student configured. This module hands it to platforms that
do the configuring — and makes the student work out what that convenience costs, in dollars per
million tokens, against their own measured throughput.

The module's centre of gravity is the arithmetic. Every engineer deploying an LLM eventually gets
asked "should we self-host or use an API?", and the honest answer requires numbers most people
never compute. By the end, students can compute them for any deployment in about five minutes,
and — importantly — can explain why utilization dominates the result far more than the hourly
rate does.

The secondary theme is the cold start, which module 6 introduced as an engineering problem and
this module converts into a business one.

## Module Learning Objectives

- **LO1** — Deploy a model to Hugging Face Inference Endpoints and configure autoscaling,
  including scale-to-zero.
- **LO2** — Explain the trade between a persistent pod and a serverless worker, and identify which
  fits a given traffic pattern. RunPod deployment is an optional hands-on extension; the required
  path measures cold starts against the Hugging Face endpoint's scale-to-zero.
- **LO3** — Calculate cost per million tokens for a deployment from its hourly rate and measured
  throughput, and compare that against a commercial API's list price.
- **LO4** — Diagnose and reduce cold-start latency on a scale-to-zero deployment.

## Lesson Sequence

| # | Lesson | Time | Serves | Depends on |
|---|--------|------|--------|-----------|
| 7.1 | Who Manages What | 10 min | LO1, LO2 (framing) | Module 6 |
| 7.2 | Hugging Face Inference Endpoints | 12 min | LO1 | 7.1 |
| 7.3 | Pods, Serverless, and Cold Starts | 13 min | LO2, LO4 | 7.2, module 6 lesson 6.2 |
| 7.4 | Lab — Two Landlords | 15 min | LO3, all | all |
| | **Total** | **50 min** | | |

Lesson 7.4 is the longest lab in the course and carries the cost arithmetic, which is the module's
most important content. Phase 3 should protect its time — if the module runs long, trim 7.1, not
7.4.

**Cost discipline** applies throughout: expected spend stated at the top of each lesson, teardown
at the bottom. This module has more ways to leave something running than any other, including an
autoscaled endpoint that looks idle and is not.

---

## Lesson 7.1 — Who Manages What

**Time:** 10 minutes | **Objective:** frames LO1 and LO2

### Concept

Present deployment options as a spectrum of responsibility rather than a list of products, so the
framework survives the products changing:

| You manage | Self-hosted GPU (module 6) | Rented pod | Managed endpoint | Commercial API |
|---|---|---|---|---|
| Hardware | yes | no | no | no |
| OS and drivers | yes | mostly | no | no |
| Container | yes | yes | yes | no |
| Serving engine | yes | yes | sometimes | no |
| Scaling | yes | yes | no | no |
| Model choice | yes | yes | yes | no |

Reading the table left to right: you give up control and gain time. The interesting property is
that **model choice survives almost the whole way** — you can run your own quantized fine-tune on
a managed endpoint. It only disappears at the commercial API, and that is the real distinction
between "hosting a model" and "buying tokens."

**What you actually buy** from a managed platform: autoscaling, TLS and a stable URL, health
monitoring and restarts, and a deployment path that does not require you to understand the
infrastructure. What you give up: control over the serving engine and its configuration, some
portability, and margin — the platform's markup over raw compute.

**The decision framework** to give students, since the specifics will change:

- How much traffic, and how variable? Steady traffic favours persistent capacity; spiky traffic
  favours scale-to-zero
- How sensitive is latency? Scale-to-zero means some users pay the cold start
- How much operations time do you have? This is the axis engineers systematically undervalue
- Do you need a specific model or a fine-tune? If yes, commercial APIs are out
- Are there data-residency or privacy constraints? These often decide the question before cost
  enters it

Name the last one properly: for many organizations the reason to self-host is not price, it is
that the data cannot leave. Cost analysis that ignores this answers a question nobody asked.

### Example

Three organizations, same model, different correct answers:

1. **A startup, 500 requests/day, one engineer.** Managed endpoint with scale-to-zero. Their
   engineer's time is worth more than the markup, and their traffic cannot justify a dedicated GPU
2. **A scale-up, 50 requests/second, steady, a platform team.** Self-hosted or rented pods. At that
   volume the markup exceeds the salary cost of managing it, and utilization is high enough that
   dedicated capacity is efficient
3. **A hospital, moderate traffic, strict data residency.** Self-hosted, on-premises. Cost is not
   the deciding factor and the analysis should say so

### Practice

Four scenarios; students place each on the spectrum and give the deciding factor in one sentence.
Include one where the answer is a commercial API — students in a self-hosting course tend to
forget it is an option, and recognizing when not to self-host is part of the objective.

### Summary

- Deployment is a spectrum of responsibility, not a product list
- You trade control for time; model choice survives until the commercial API
- Traffic volume, traffic variability, latency sensitivity, ops capacity, and data constraints
  decide it
- Engineers systematically undervalue their own operations time
- Sometimes the right answer is not to self-host

**Hook to 7.2:** Start at the managed end, where the platform does the most and you do the least.

---

## Lesson 7.2 — Hugging Face Inference Endpoints

**Time:** 12 minutes | **Objective:** LO1

### Concept

The deployment path is short: choose a model repository, choose hardware, choose a container
approach, and the platform builds and serves it behind a stable HTTPS URL.

**The concepts that matter**, taught so they transfer to the other platforms:

- **Instance sizing.** Same arithmetic as module 1 — weights plus KV cache plus headroom. Larger
  instances cost more per hour and serve more concurrency; the right size is the smallest that
  meets your latency target at your peak concurrency, which is a measurement, not a guess
- **Autoscaling.** Minimum and maximum replica counts, with a scaling signal. Setting the minimum
  above zero means always-on capacity and always-on billing
- **Scale-to-zero.** Minimum of zero: no traffic, no instances, no cost. The first request after an
  idle period pays a full cold start — potentially minutes. This is the central trade of the
  lesson, and lesson 7.3 quantifies it
- **Custom containers.** The default container is convenient and generic. Supplying your own image
  — the one from module 6 — gives you vLLM with your configuration, your quantized weights, and
  your readiness endpoint. This is the path the course takes, because it connects modules 6, 7, and
  8 into one artifact
- **Private endpoints and access control.** Endpoints can be public, protected by a token, or
  network-restricted. Note that the default is not always the most restrictive and should be
  checked

**Money callout.** Endpoints bill per hour of uptime. Teach all three stop mechanisms explicitly:
scale-to-zero (automatic, after the idle timeout), **pause** (manual, immediate, preserves config),
and delete (removes config). The lesson must land that pausing is the habit, because it does not
depend on the scaling configuration being correct. Students pause between sessions and delete at the
end of the course. This is the most likely place for someone to accumulate an unwanted bill, because
an idle Running endpoint looks like nothing is happening.

### Example

A full deployment: repository selection, hardware choice justified by module 1 arithmetic,
autoscaling configuration, deployment, waiting for readiness, and a first request. Show the
readiness state transitions — students should recognize this as exactly the liveness/readiness
distinction from module 6, now visible in someone else's control plane.

Then deploy the module 6 custom image to the same platform and show that the API surface is
identical while the engine underneath is now vLLM with the student's configuration.

Close with deletion and billing confirmation.

**Content Writer: verify the current console flow, tier names, and pricing at authoring time, and
date the pricing.** Prices change; write the *method* for finding the current rate so the lesson
degrades gracefully rather than becoming wrong.

### Practice

1. **Size it.** Given the model, a target of 20 concurrent requests, and 2,048-token contexts, use
   module 1's formula to determine required VRAM, then pick the smallest tier that fits with
   headroom. State the headroom you left and why
2. **Configure autoscaling** for two traffic patterns: office-hours-only internal traffic, and
   consumer traffic with unpredictable spikes. Different minimum replica settings, and the
   reasoning is what matters
3. **Estimate monthly cost** for both configurations at a stated hourly rate. The office-hours one
   should be dramatically cheaper if scale-to-zero is used, and students should notice that the
   saving comes from *utilization*, not from a cheaper machine — which sets up lesson 7.4

### Summary

- Managed endpoints: choose a model, a size, and a scaling policy; get a stable URL
- Size from module 1's memory arithmetic plus measured concurrency, not intuition
- Scale-to-zero eliminates idle cost and imposes cold starts on some users
- Custom containers let you bring your own engine and quantized weights
- Billing is per hour of existence — delete endpoints and confirm deletion

**Hook to 7.3:** Managed endpoints hide the machine. The other model — renting the machine
directly — is cheaper and hands you back the responsibility. And both force a decision about what
happens when nothing is running.

---

## Lesson 7.3 — Pods, Serverless, and Cold Starts

**Time:** 13 minutes | **Objectives:** LO2, LO4

### Concept

**Two rental shapes**, contrasted directly:

**Persistent pods.** You rent a GPU by the hour. It exists until you destroy it. You run your
container, manage the process, and expose the port. Cheapest per GPU-hour, and you pay for every
hour whether traffic arrives or not. *Fits steady, predictable traffic — where utilization is
high enough that always-on capacity is efficient.*

**Serverless workers.** You supply a container image and a handler. The platform runs instances
on demand, scales with load, and scales to zero. You pay per second of execution. *Fits sporadic
or spiky traffic — where always-on capacity would idle most of the time.*

The dividing question is not which is cheaper per hour — the pod always is. It is **what fraction
of the hours you would actually use.** Below roughly 20–30% utilization, serverless usually wins
despite the per-second premium; above it, the pod does. Give students the reasoning rather than
the threshold, since the threshold moves with pricing.

**Cold starts, decomposed** — this is LO4 and the lesson's technical core. Three components,
attacked differently:

| Component | What happens | How to reduce it |
|---|---|---|
| **Container pull** | Image fetched to the worker | Smaller image (module 6, lesson 6.1); platform image caching |
| **Weight load** | Model read into VRAM | Bake weights in or use a cached volume (6.2); smaller quantized weights (module 4) |
| **Engine warmup** | Kernels compiled, buffers allocated, first inference | Warmup inference in the readiness check (6.4); lower graph optimization level (module 2, lesson 2.4) |

Point out explicitly that every mitigation is something the course already taught for another
reason. **Module 4's quantization was sold as a speed and memory win; here it is also a cold-start
win, because a 0.8 GB model loads far faster than a 3.1 GB one.** Module 2's optimization-level
trade — load time versus run speed — now has a price attached, and for a scale-to-zero deployment
the answer may genuinely flip. That convergence is worth naming; it is the moment the course's
parts visibly connect.

**Platform mitigations:** cached images, cached volumes, and warm pools (keeping N workers alive at
cost). A warm pool of 1 is a middle position between scale-to-zero and always-on, and it is often
the right production answer.

**The user-facing question**, which students must be able to reason about: with scale-to-zero,
what fraction of your users hit a cold start? It depends on traffic pattern, not just idle
timeout. Bursty traffic means one unlucky user per burst and the rest arrive warm. Evenly spread
sparse traffic can mean nearly *every* user pays it. Same request volume, completely different
user experience — and this is exactly why an average latency figure would hide it, which is module
1, lesson 1.3, arriving with real stakes.

### Example

Deploy the module 6 image to a persistent pod: create, run the container, expose the port, hit the
endpoint. Then deploy the same image as a serverless worker: the handler wrapper, the deployment,
and a first request.

Then the cold-start measurement, done properly: let the deployment idle past the timeout, send one
request, and measure end to end. Repeat immediately for a warm number. Report the breakdown from
the platform's logs — pull, load, warmup — with real durations. Then apply one mitigation (the
quantized weights from module 4) and re-measure, showing the improvement.

Close with teardown of both, and confirmation.

### Practice

1. **Choose a shape.** Three traffic patterns with request counts and distributions — steady 10
   requests/second; 500 requests concentrated in one hour daily; 50 requests scattered evenly
   across 24 hours. Pod or serverless for each, with the utilization estimate that decides it
2. **Attack a cold start.** Given a breakdown — 45 s pull, 90 s load, 20 s warmup — rank the three
   mitigations you would apply and estimate each one's effect. *(Load dominates: quantization and
   weight strategy first. Then image size. Warmup is smallest and cheapest to fix.)*
3. **Estimate user impact.** With a 5-minute idle timeout and a 155-second cold start, what
   fraction of users hit a cold start under bursty traffic versus evenly spread traffic at the same
   daily volume? Model answer should show the two differing by an order of magnitude

### Summary

- Pods are cheaper per hour and always billing; serverless costs more per second and scales to zero
- Utilization decides between them, not the hourly rate
- Cold start = pull + load + warmup, each with a distinct mitigation
- Quantization, small images, and warmup checks are cold-start levers you already built
- Traffic *shape* determines how many users experience a cold start, not just traffic volume

**Hook to 7.4:** Four ways to run the same model are now available to you, with wildly different
bills. Time to compute what each one actually costs per million tokens — using your own measured
throughput, not a vendor's.

---

## Lesson 7.4 — Lab: Two Landlords

**Time:** 15 minutes | **Objectives:** LO3, integrates all

### Concept

**The cost formula**, given its own callout because it is the module's most valuable takeaway:

```
                     hourly rate
$ per million tokens = ───────────────────────────  x  1,000,000
                       tokens/sec  x  3,600
```

Then the correction that makes it honest:

```
effective $/M tokens = $/M tokens  ÷  utilization
```

**Utilization is the term that dominates.** A GPU at $1.20/hour producing 800 tokens/sec costs
about $0.42 per million tokens at full utilization. At 10% utilization — which is what a dedicated
instance serving modest traffic actually achieves — it costs $4.17. The hardware did not change;
the bill per useful token grew tenfold.

State the consequence directly, because it is what students will actually use professionally:
**most self-hosting cost comparisons are wrong because they assume 100% utilization.** A comparison
that ignores utilization will recommend self-hosting in cases where it is several times more
expensive. When a student is later asked whether to self-host, this is the correction they should
make first.

Second point: **the throughput number in the denominator must be measured, not quoted.** It
depends on the workload shape, which module 5 established changes everything. Cost per million
tokens for a chat workload and a summarization workload on identical hardware are different
numbers.

### Example

A fully worked comparison across all four options with real measured numbers, in the format
students will reproduce:

| Option | $/hour | Measured tok/s | $/M @ 100% | $/M @ 25% | $/M @ 5% |
|---|---|---|---|---|---|
| Self-managed pod (module 6) | | | | | |
| HF endpoint, always-on | | | | | |
| RunPod serverless | per-second | | | n/a — pays only for use | |
| Commercial API | list price | n/a | fixed | fixed | fixed |

**Content Writer: fill this from actual measurements and current published prices, and date the
table.** Two things to draw out in the walkthrough: serverless is largely insensitive to
utilization, which is its entire value proposition, and the commercial API's fixed price becomes
the benchmark that self-hosting must beat at *your* utilization rather than at full.

### Practice

**1 — Deploy to both platforms.** The Hugging Face endpoint from 7.2 and the RunPod serverless
worker from 7.3, both running your module 6 image.

**2 — Benchmark both.** Run the module 5 harness against both endpoints, using the same two
workload shapes from module 5's lab. Record TTFT, TPOT, throughput, and percentiles.

Flag the measurement subtlety in the lesson: these numbers include network latency to the endpoint,
which the local measurements did not. Students should note the region they deployed to and expect
TTFT to be higher than local for that reason alone. Comparing a remote TTFT to a local one without
accounting for the network is exactly the kind of unstated-conditions error module 5 warned about.

**3 — Measure cold starts.** For the serverless deployment: idle past the timeout, then measure
first-request latency. Repeat three times. Report median and the warm-request latency for
comparison. Get the component breakdown from the logs if the platform provides it.

**4 — Build the cost table.** Four rows — self-managed pod, HF endpoint, RunPod serverless,
commercial API — at three utilization levels, using each row's *own measured* throughput.

**5 — Answer the two questions.** Using your own table:

- Which would you choose for **100 requests/day**?
- Which for **100 requests/second**?

These must be different answers, and the write-up must cite the specific rows that decide each.
Students who reach the same answer for both have made an arithmetic error or ignored utilization,
and the lesson should say so.

**6 — Tear down.** Delete the HF endpoint. Delete the serverless deployment. Destroy any pod.
Confirm each in the console and confirm billing stopped. **List this as a checklist and require
it** — this module leaves the most things running.

### Summary

- Cost per million tokens = hourly rate ÷ (tokens/sec × 3,600), scaled by utilization
- Utilization dominates the result far more than the hourly rate does
- Most self-hosting comparisons are wrong because they assume full utilization
- Throughput must be your measurement, at your workload shape
- Serverless trades a per-second premium for insensitivity to utilization
- Low volume and high volume have genuinely different right answers
- Delete everything and confirm

**Hook to module 8:** These platforms handle the infrastructure and, in exchange, limit what you
can change. Module 8 goes where most production LLM systems actually live — the hyperscalers —
where you get the control back along with the responsibility, the IAM, and the observability.

---

## Notes for Phase 3 (Content Writing)

- **Word budget.** 7.1–7.3 at 1,300–1,700 words; 7.4 at 2,000 words. Module total ~6,700 words.
- **Date every price.** Add a standing note that prices change and the lesson teaches the method,
  not the numbers. Put pricing in one clearly marked, easily updated block per platform rather
  than scattered through the prose — this is the fastest-rotting content in the course.
- **Teardown checklist** at the end of 7.4, formatted as an actual checklist with confirmation
  steps. This module creates the most billable resources.
- **Do not narrate console UIs.** Describe what to configure and why.
- **The cost formula gets a prominent callout** and is repeated in the capstone brief.
- **Network latency in remote measurements** must be flagged where students first measure a remote
  endpoint, or they will misread the comparison against local numbers.
- **Define on first use:** managed endpoint, autoscaling, replica, scale-to-zero, cold start, warm
  pool, persistent pod, serverless worker, handler, utilization, cost per million tokens, data
  residency.
- **Callouts:** *Cost* (every lesson), *Formula* (cost per million tokens, with the utilization
  correction), *Common mistake* (assuming 100% utilization; quoting vendor throughput; comparing
  remote and local latency without noting the network; pausing instead of deleting), *Coming up*
  (module 8's hyperscaler comparison uses this same table format).

## Notes for Phase 4 (Assessment)

- Given an hourly rate and measured throughput, compute cost per million tokens
- Given the same deployment at 10% utilization, recompute and explain the difference
- Given a traffic pattern, choose pod versus serverless and show the utilization estimate
- Given a cold-start breakdown, rank mitigations by expected effect
- Given two traffic shapes at equal volume, estimate what fraction of users hit a cold start
- Given a scenario with a data-residency constraint, recognize that cost is not the deciding factor
- Include one scenario where the correct answer is a commercial API

## Open items

- **Verify RunPod serverless still requires a handler wrapper** around an OpenAI-compatible server,
  and document the wrapper if so. If the platform now supports the image directly, the lab is
  simpler and 7.3 should be rewritten accordingly. Determine this before writing.
- **Free-tier limits on Hugging Face Inference Endpoints** should be checked. If GPU endpoints
  require a paid plan, say so at the top of the module and adjust the stated budget.
- **Total module spend** must be measured on a real run-through and stated in the module opening.
  The course budget is $3–8 across modules 6–8, and this module is the largest share (Hugging Face
  endpoint time). Confirm the promise holds on a real run-through.
