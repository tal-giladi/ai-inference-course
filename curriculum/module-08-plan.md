# Module 8 — Cloud Deployment and Capstone

**Module plan — Phase 2 (Module Architecture)**

**Duration:** 60 minutes | **Hardware:** Rented GPU / cloud account | **Prerequisites:** Modules 6–7

---

## Module Purpose

The final module puts the model where most production LLM systems actually live, and then hands
the course back to the student.

Two jobs. **Deploy to a hyperscaler properly** — registry, model registration, endpoint,
autoscaling, IAM, monitoring — and understand that the three major clouds are the same five steps
with different vocabulary. **Then instrument it**, because a deployment nobody can observe is a
deployment nobody can operate, and every metric worth watching is one the course already taught.

The module ends by assigning the capstone, which is the course's actual assessment: take
everything from module 1 forward and defend a set of engineering decisions with your own numbers.

## Module Learning Objectives

- **LO1** — Deploy a containerized inference server to a managed cloud service — AWS SageMaker,
  GCP Vertex AI, or Azure ML — including the container registry and IAM setup it requires.
- **LO2** — Instrument a deployment with the metrics and logs needed to operate it: latency
  percentiles, throughput, error rate, GPU utilization, and queue depth.
- **LO3** — Compare the three hyperscalers' inference offerings on the axes that decide real
  projects: GPU availability, cold start, cost model, and lock-in.

## Lesson Sequence

| # | Lesson | Time | Serves | Depends on |
|---|--------|------|--------|-----------|
| 8.1 | One Pattern, Three Vocabularies | 12 min | LO1 | Modules 6–7 |
| 8.2 | Choosing a Cloud | 13 min | LO3 | 8.1 |
| 8.3 | Observability for Inference | 12 min | LO2 | Modules 1, 3, 5 |
| 8.4 | Lab — Production Deployment | 13 min | LO1, LO2 | all |
| 8.5 | The Capstone Brief | 10 min | — (assigns final assessment) | entire course |
| | **Total** | **60 min** | | |

Five lessons rather than four, because the capstone brief needs real time — students must leave
understanding what is being asked and what a good submission looks like. Do not let 8.5 become a
rushed postscript; if the module runs long, trim 8.2.

---

## Lesson 8.1 — One Pattern, Three Vocabularies

**Time:** 12 minutes | **Objective:** LO1

### Concept

The single most useful idea in this module, stated first: **all three hyperscalers implement the
same five-step pattern.** Learn the pattern, then translate.

1. **Push the image to a container registry.** The cloud's own registry, authenticated
2. **Register a model.** Point at the image and, usually, at weights in object storage
3. **Create an endpoint.** Choose instance type and count; the platform runs your container behind
   a managed URL
4. **Configure autoscaling.** Minimum and maximum instances, and a scaling signal
5. **Wire up monitoring.** Metrics and logs to the cloud's observability service

The vocabulary map:

| Step | AWS SageMaker | GCP Vertex AI | Azure ML |
|---|---|---|---|
| Registry | ECR | Artifact Registry | ACR |
| Register | Model | Model | Registered Model |
| Endpoint | Endpoint + Endpoint Config | Endpoint + deployed Model | Online Endpoint + Deployment |
| Scale | Scaling policy | Autoscaling config | Scale settings |
| Observe | CloudWatch | Cloud Monitoring | Azure Monitor |

Tell students explicitly that learning one deeply and translating is more efficient than learning
three shallowly, and that this table is how they translate.

**What is genuinely different from module 7**, and why anyone accepts the extra work:

- **IAM.** Every action is permissioned. This is the largest single source of first-deployment
  failures, and it is not incidental complexity — it is what makes the platform usable by an
  organization rather than a person
- **Your own network.** Endpoints can live inside a private network with no public exposure. This
  is frequently the actual reason a company is on a hyperscaler at all
- **Integration.** Same identity, logging, billing, and compliance boundary as everything else the
  organization runs
- **GPU quota.** You cannot simply request a GPU. Accounts have quotas, often zero by default, and
  raising them takes time — sometimes days. **This is the constraint that surprises teams late,
  and it belongs in a callout.** Students planning a capstone deployment must check quota before
  the day they need it

**IAM, taught as a principle rather than a syntax.** The endpoint needs an execution identity that
can: pull the image from the registry, read weights from object storage, and write logs and
metrics. That is the complete list for a basic deployment. The principle is least privilege —
grant exactly those three and nothing more — and the practical advice is that when a deployment
fails to start, permissions are the first thing to check and the error messages rarely say so
clearly.

### Example

Walk the five steps concretely on one cloud, end to end, with the module 6 image: authenticate to
the registry, tag and push, register the model, create the endpoint with an execution role showing
the three permissions, wait for it to become ready, and send a request.

Then show the *same five steps* named in the other two clouds' terms, briefly, so the translation
is demonstrated rather than asserted.

Include one realistic failure and its diagnosis: an endpoint that fails to start because the
execution role cannot pull the image. Show the unhelpful error and the reasoning that gets to the
cause. This is the most common first-deployment experience, and seeing it once saves an hour.

### Practice

1. **Translate.** Given a deployment described in AWS terms, write the equivalent sequence in GCP
   or Azure vocabulary
2. **Diagnose permissions.** Three symptoms — endpoint fails to start with an image pull error;
   starts but cannot load weights; runs but produces no metrics — name the missing permission in
   each
3. **Plan for quota.** *You need four GPU instances for a launch in two weeks. What do you check
   today?* Answer: current quota in the target region, request an increase immediately, and
   confirm the specific instance family is available there — quota is per region and per family

### Summary

- All three clouds are the same five steps: push, register, endpoint, scale, observe
- The vocabulary differs; the shape does not — learn one, translate with the table
- IAM is the main new complexity and the main cause of first-deployment failure
- Least privilege for an endpoint means three permissions: pull image, read weights, write logs
- Check GPU quota early; it is per region and per instance family and can take days

**Hook to 8.2:** The pattern is the same everywhere, which raises the obvious question: does the
choice of cloud matter at all? For LLM inference specifically, it does — on axes that have little
to do with the deployment mechanics.

---

## Lesson 8.2 — Choosing a Cloud

**Time:** 13 minutes | **Objective:** LO3

### Concept

Give students durable axes rather than a product comparison that will be wrong within a year.

**Axis 1 — GPU availability and quota.** The most practical differentiator. Can you get the GPUs
you need, in the region you need, at the quota you need? This varies by cloud, by region, and by
month. Advice: check current availability in your target region before committing, and treat
capacity as a real constraint rather than an assumption.

**Axis 2 — Cold start and scaling behaviour.** How long from scaling decision to serving traffic?
Hyperscaler endpoints are generally slower to scale than the module 7 platforms, because they are
provisioning heavier infrastructure. Whether scale-to-zero is supported at all varies. For spiky
traffic this can be the deciding axis.

**Axis 3 — Cost model.** Per-instance-hour is the norm, with committed-use discounts for
predictable load that are large enough to change the analysis. The module 7 formula applies
unchanged, and utilization still dominates. Add the parts people forget: data egress, storage,
load balancers, and the monitoring service itself. Say plainly that the GPU line item is usually
most but not all of the bill.

**Axis 4 — Lock-in.** How much rewriting to leave? Rank it honestly:

- **Low** — your own container running a standard engine behind an OpenAI-compatible API. Moving
  means redoing deployment configuration. This is what the course built, deliberately
- **Medium** — platform-specific SDK integration, custom serving handlers, platform-managed
  artifacts
- **High** — proprietary model endpoints and platform-native model formats. Moving means
  re-engineering

Name the design decision: **the container built in module 6 is the low-lock-in choice, and that
was intentional.** The same image deployed to RunPod in module 7 deploys to any hyperscaler here.
Portability was a design goal, not an accident, and students should recognize that they have it.

**Axis 5 — What the organization already uses.** Usually the real answer. Identity, networking,
compliance, billing, and the team's existing expertise all live in one cloud already. A modest
technical advantage elsewhere rarely outweighs it, and an analysis that ignores this is naive.

**Content Writer: keep the specific per-cloud strengths brief and clearly dated**, or omit
specifics and teach the axes. A dated comparison table is honest; an undated one becomes wrong
silently.

### Example

Three organizations choosing, each landing differently for a defensible reason:

1. **Already all-in on AWS, moderate steady traffic.** SageMaker. Axis 5 decides it before the
   others are consulted, and that is correct rather than lazy
2. **Multi-cloud by policy, spiky traffic, portability required.** Container-based deployment on
   whichever cloud has capacity, with the same image everywhere — low lock-in as an explicit
   requirement
3. **A research team needing scarce high-end GPUs.** Whoever has capacity in an acceptable region.
   Axis 1 dominates; nothing else matters if you cannot get the hardware

### Practice

1. **Score a decision.** Given an organization profile — existing cloud, traffic pattern, latency
   requirement, compliance constraints — rank the five axes by importance for *that* organization
   and recommend an approach
2. **Estimate the full bill.** Given an instance rate, a traffic volume, and stated egress and
   storage, compute total monthly cost and identify which non-GPU line items are non-trivial
3. **Assess lock-in.** Two designs — one using a platform-native serving handler, one using a
   portable container — estimate the migration effort for each and state what you would give up
   by choosing the portable one *(some platform conveniences; usually worth it)*

### Summary

- Five axes: GPU availability, cold start, cost model, lock-in, and existing organizational cloud
- The last one usually decides it, and that is a legitimate reason
- Availability and quota are real constraints, per region and per instance family
- Your portable container is a low-lock-in design, chosen deliberately
- The GPU line is most of the bill but not all of it

**Hook to 8.3:** A deployed endpoint you cannot see inside is one you cannot operate. The metrics
that matter are ones you have been using since module 1.

---

## Lesson 8.3 — Observability for Inference

**Time:** 12 minutes | **Objective:** LO2

### Concept

Start from the general and specialize. The four golden signals — latency, traffic, errors,
saturation — apply to any service. For inference, each has a specific form, and every one is
already familiar.

| Signal | Generic | For inference | First seen |
|---|---|---|---|
| **Latency** | Request duration | TTFT and TPOT separately, at p50/p90/p99 | Module 1 |
| **Traffic** | Requests/sec | Requests/sec *and* tokens/sec — they are not proportional | Module 1 |
| **Errors** | Error rate | HTTP errors, plus timeouts, OOM, and truncated generations | Module 6 |
| **Saturation** | Utilization | GPU utilization, KV cache utilization, queue depth | Modules 3, 5 |

**Why TTFT and TPOT must be separate**, restated because it now has operational consequences: a
single latency metric conflates prefill and decode. If TTFT rises while TPOT holds steady, prompts
got longer or the queue is backing up. If TPOT rises while TTFT holds, the machine is contended or
throttled. One combined number cannot distinguish those, and they need different responses.

**Why tokens/sec and requests/sec are both needed:** requests/sec can hold perfectly steady while
token volume — and therefore cost and load — doubles, because users started asking for longer
answers. Capacity is consumed in tokens; only tokens/sec reveals that.

**The inference-specific saturation metrics**, and what each one indicates:

- **KV cache utilization** — approaching 100% means memory capacity limits concurrency. Module 5's
  bottleneck table, on a dashboard
- **Queue depth** — sustained non-zero means you are past the knee from module 5, lesson 5.2. The
  single best early warning of overload
- **GPU utilization** — high with low throughput suggests inefficiency; low with a deep queue
  points at a memory or client bottleneck

**Logging.** Log per request: token counts in and out, latency components, model version, and a
correlation ID. Then the privacy rule, stated firmly: **prompts and completions are user data.**
Logging them wholesale creates a compliance liability, and in many jurisdictions and contracts it
is prohibited. Log metadata by default; log content only deliberately, with retention limits and a
stated purpose.

**Alerting.** Alert on symptoms users feel, not on internal counters: p99 latency above the
requirement, sustained error rate, queue depth non-zero for a sustained window, endpoint
unhealthy. Do not alert on GPU utilization being high — that is a healthy busy server, and it is
the classic noisy alert that trains people to ignore the dashboard.

### Example

A complete dashboard specification: six panels, the metric in each, the visualization, and a
sentence on what "normal" looks like. Give the panel list explicitly so students build the same
thing:

1. TTFT p50/p90/p99 over time
2. TPOT p50/p90/p99 over time
3. Requests/sec and tokens/sec on shared axes
4. Error rate by type
5. GPU utilization and KV cache utilization
6. Queue depth

Then three incident walkthroughs, each read from the dashboard to a cause and an action:

- **TTFT climbing, TPOT flat, queue depth rising.** More traffic than capacity. Scale out
- **TPOT doubled, traffic unchanged, GPU utilization normal.** Something else is contending, or
  the instance is throttled. Check for a noisy neighbour or a changed instance type
- **Error rate rising, KV cache at 100%, queue depth deep.** Memory capacity exhausted; requests
  rejected. Reduce max sequences or max length, or scale out — and note that quantization would
  have prevented it

The third case is the course converging: a module 8 dashboard reading whose best fix is a module 4
technique.

### Practice

1. **Read a dashboard.** Given three metric snapshots, diagnose each and prescribe an action.
   Include one where everything is fine and the correct answer is to do nothing — the same skill
   as module 5's healthy-system case
2. **Design alerts.** Given a service requirement (p99 under 5 seconds, 99.5% success), specify
   alert conditions and thresholds. Then identify which of four proposed alerts would be noisy and
   should be removed
3. **Fix a logging policy.** Given a policy that logs full prompts and completions indefinitely,
   identify the risks and propose a revision that preserves debuggability

### Summary

- Four golden signals, each with an inference-specific form you already know
- TTFT and TPOT must be tracked separately — they indicate different problems
- Track tokens/sec as well as requests/sec; capacity is consumed in tokens
- KV cache utilization and queue depth are the inference-specific saturation metrics
- Log metadata freely, content deliberately — prompts are user data
- Alert on what users feel, never on utilization alone

**Hook to 8.4:** Deploy it, instrument it, and measure it against every number you have collected
since module 1.

---

## Lesson 8.4 — Lab: Production Deployment

**Time:** 13 minutes | **Objectives:** LO1, LO2

### Concept

Two notes, then work. **Check GPU quota before starting** — if it is zero, the request may take
days, and the fallback path below applies. **State expected spend** and set the teardown
expectation up front.

### Example

The reference walkthrough on the chosen cloud, following the five steps, with the IAM role shown
explicitly and each permission justified.

### Practice

**1 — Deploy.** Push the module 6 image to the cloud registry. Register the model. Create the
endpoint with a least-privilege execution role. Wait for ready. Send a request.

Record the time from deployment initiation to first successful response. This is the production
cold start, and it will likely be considerably longer than module 7's — that comparison is a real
finding worth writing down.

**2 — Autoscale.** Configure minimum and maximum instances with a scaling signal. State which
signal you chose and why. If the platform supports scale-to-zero, note whether you enabled it and
what that implies for your users.

**3 — Instrument.** Build the six-panel dashboard from lesson 8.3. Confirm each panel populates
with real data. Take a screenshot for the capstone submission.

**4 — Benchmark production.** Run the module 5 harness against the production endpoint, using the
same two workload shapes. Add the final rows to `results.md`.

**5 — The full comparison.** Assemble every measurement from the entire course into one table:

| Deployment | Hardware | Chat tok/s | Summ. tok/s | p99 (s) | $/M @ 25% | Cold start |
|---|---|---|---|---|---|---|
| Laptop CPU, PyTorch FP16 | | | | | n/a | n/a |
| Laptop CPU, ONNX tuned | | | | | n/a | n/a |
| Laptop CPU, INT4 | | | | | n/a | n/a |
| Rented GPU, container | | | | | | |
| HF endpoint | | | | | | |
| RunPod serverless | | | | | | |
| Cloud endpoint | | | | | | |
| Commercial API | | | | | n/a | |

Every row is a measurement the student took. Say so — this table is the course, and it is the
capstone's central artifact.

**6 — Tear down.** Delete the endpoint, the registered model, and the registry image. Confirm each.
Check the billing console. Checklist format, required.

### Summary

- You deployed to a hyperscaler, with least-privilege IAM, autoscaling, and a working dashboard
- Production cold start is longer than the managed platforms', and you measured the difference
- Every deployment in the course is now in one comparison table, measured identically
- Tear down and confirm

**Hook to 8.5:** One thing remains: using all of it to make a decision and defend it.

---

## Lesson 8.5 — The Capstone Brief

**Time:** 10 minutes

### Concept

Present the capstone properly rather than as an appendix. Students should leave knowing the
scenario, the four deliverables, how they will be graded, and — stated explicitly — that there is
no single correct deployment choice.

**The framing to deliver clearly:** the capstone does not test whether they picked the option the
instructor had in mind. It tests whether their reasoning is supported by measurements they took.
Two students who choose differently can both score full marks. A student who chooses the option an
expert would pick, with no evidence, does not.

Walk through the scenario, each deliverable with its acceptance criteria, and the rubric. Then
show a short worked fragment of a decision memo — two or three sentences that cite specific rows
from a results table — so students can see what "defended with numbers" looks like in practice.
Contrast it with a plausible-sounding claim that cites nothing.

**Practical guidance:** most of the work is already done. Modules 1–5 produced the variant
benchmarks; modules 6–8 produced the deployment measurements and the cost table. The remaining
work is deploying the chosen configuration cleanly and writing the memo. Say this — students
looking at a capstone brief in the last ten minutes of a course need to know it is a synthesis,
not a new project.

**Warn about the results file.** Reconstructing missing measurements at this stage means redoing
labs and re-renting GPUs. Anyone with gaps should identify them now.

### Summary

- The capstone is a synthesis of work already done, plus one clean deployment and a memo
- Four deliverables: working endpoint, results table, cost model, decision memo
- Graded on evidence, not on which option you chose
- Check your results file for gaps now, not later

### Course close

Two paragraphs, no more. Name what they can now do that they could not at the start: measure
inference properly, predict memory fit, export and quantize, serve with continuous batching,
deploy to four kinds of target, and price all of it. Note that these skills transfer — the model
was 1.5B because laptops are small, but every technique applies unchanged to a 70B model on
serious hardware, and the arithmetic they learned in module 1 is how they will size it.

Then point outward: what this course deliberately left out (training and fine-tuning, multi-GPU
and tensor parallelism, speculative decoding, structured output and constrained generation,
multi-model routing) and where each is worth reading next. Frame these as the obvious next
questions, which they are.

---

## Notes for Phase 3 (Content Writing)

- **Word budget.** 8.1–8.3 at 1,300–1,700 words; 8.4 at 1,600–1,800; 8.5 at 1,000–1,200. Module
  total ~7,000 words.
- **Pick one cloud for the worked example** and translate to the others. AWS SageMaker is the
  reasonable default on install base; state the choice and the reason in the module opening.
- **Teach the pattern, not the console.** The five-step vocabulary table is the durable asset here;
  UI paths rot fastest.
- **Cloud accounts are a prerequisite with lead time.** Flag at the top of the module that students
  need an account with GPU quota, and that quota requests can take days. This must appear in the
  module 7 close as well, so nobody discovers it on the day.
- **Fallback path required.** Some students will not obtain GPU quota. Provide an explicit
  alternative: deploy to a CPU instance on the same cloud, complete all five steps and the full
  dashboard, and use module 7's GPU numbers for the comparison table. Every deliverable stays
  reachable; only the throughput row changes. Write this as a first-class path, not an apology.
- **Date the cloud comparison** or keep it to axes.
- **The dashboard screenshot** is a capstone deliverable — specify the six panels precisely so
  submissions are comparable.
- **Define on first use:** container registry, model registration, endpoint, execution role, least
  privilege, GPU quota, golden signals, correlation ID, committed-use discount, lock-in.
- **Callouts:** *Cost*, *Quota warning* (prominent, early, repeated in module 7's close),
  *Common mistake* (IAM as first suspect for start failures; alerting on GPU utilization; logging
  prompts wholesale), *Privacy* (prompts are user data).

## Notes for Phase 4 (Assessment)

- Translate a deployment between cloud vocabularies
- Given a start failure, identify the missing permission
- Given an organization profile, rank the five axes and recommend an approach with reasoning
- Given a dashboard snapshot, diagnose and prescribe — including one healthy case
- Given a service requirement, specify alerts and identify which proposed alerts are noisy
- Given a logging policy that captures prompts indefinitely, identify the risk and revise it
- The capstone itself is this module's major assessment; the quiz should be lighter than modules
  1–7's to leave room for it

## Open items

- **Confirm the fallback path works end to end.** A CPU-instance deployment must genuinely support
  all five steps and a populated dashboard on the chosen cloud, or the fallback fails the students
  who need it most. Test before writing 8.4.
- **Cloud free-tier reality.** Free tiers rarely include GPU instances. State expected spend for
  this module honestly and confirm the course's $3–8 total across modules 6–8 still holds. Note that
  module 8 now has two fallback paths (a CPU cloud instance, or reusing the module 7 Hugging Face
  endpoint), so a student without GPU quota spends nothing extra here.
- **Decide the reference cloud** before writing, since every example depends on it.
