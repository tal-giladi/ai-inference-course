# Lesson 8.4 — Lab: Production Deployment

**Module 8: Cloud Deployment and Capstone** · 13 minutes · Cloud account

---

## Introduction

Five steps, a dashboard, and the table that is the whole course.

> **⚠️ Before you start: check your GPU quota**
>
> If it is zero and an increase has not been granted, use the **CPU fallback path** below. It
> completes every deliverable.

> **💰 Expected cost: $2–5.** Teardown checklist at the end. Required.

## If you cannot get GPU quota

Two first-class alternatives. Neither is a consolation prize — both complete every capstone
deliverable.

**Option A — deploy to a CPU instance on the same cloud.** You complete all five steps, exercise IAM
correctly, build the full six-panel dashboard, and measure a real production endpoint. Everything
about the *deployment engineering* is identical; only the throughput number differs.

**Option B — use your Hugging Face endpoint as the production target.** You already have one from
module 7, running your own container on a real GPU with autoscaling. Resume it (module 7 told you to
pause, not delete), build the dashboard against its metrics, and treat it as the production
deployment for the capstone.

**In either case**, still work through lesson 8.1's five steps and the IAM reasoning on paper for
your chosen cloud — the vocabulary translation and the least-privilege model are assessed, and they
are the transferable part.

For the comparison table, use your **module 7 GPU numbers** for the throughput row, clearly labelled
as measured on a different platform. You lose one measurement. You lose nothing conceptual.

## Exercise 1 — Deploy

Following lesson 8.1's five steps:

1. **Push** your module 6 image to the cloud registry
2. **Register** the model, referencing the image
3. **Create** the endpoint with a **least-privilege execution role** — exactly the three
   permissions: pull image, read weights, write logs
4. Wait for the endpoint to reach service
5. Send a request and confirm a response

**Record the time from deployment initiation to first successful response.**

```
deployment initiated:            ______
first successful response:       ______
production cold start:           ______ s
```

> **Compare this against module 7.** It will likely be considerably longer — hyperscalers provision
> heavier infrastructure, which is lesson 8.2's axis 2 made concrete. That comparison is a real
> finding. Write it down.

If the endpoint fails to start, work through lesson 8.1's diagnostic order: logs present or absent
first, then registry permission, then storage permission, then health check grace period against
your module 6 load time.

## Exercise 2 — Autoscale

Configure minimum and maximum instances with a scaling signal.

Record:

```
minimum instances:   ______     why: ______
maximum instances:   ______     why: ______
scaling signal:      ______     why: ______
scale-to-zero:       yes / no   implication for users: ______
```

The "why" fields are the exercise. A scaling configuration you cannot justify is a guess, and
lesson 7.2's practice gave you the reasoning: traffic pattern determines the minimum, latency
requirement determines whether scale-to-zero is acceptable.

## Exercise 3 — Instrument

Build the **six-panel dashboard** from lesson 8.3:

1. TTFT p50/p90/p99
2. TPOT p50/p90/p99
3. Requests/sec and tokens/sec
4. Error rate by type
5. GPU utilization and KV cache utilization
6. Queue depth

**Confirm each panel populates with real data** — an empty panel is a missing metric or a missing
permission, and finding that now is better than finding it during an incident.

Generate some load so the panels have something to show.

**Take a screenshot.** It is a capstone deliverable.

## Exercise 4 — Benchmark production

Run the **module 5 harness** against the production endpoint, using both workload shapes.

Same harness, same shapes, same method — which is exactly why lesson 5.4 required the harness to
accept an HTTP target. This comparison is only valid because the measurement code is identical.

Add the final rows to `results.md`.

Note the region you deployed to and remember that these numbers include network latency (module 7,
lesson 7.4).

## Exercise 5 — The full comparison

Assemble every measurement from the entire course into one table.

| Deployment | Hardware | Chat tok/s | Summ. tok/s | p99 (s) | $/M @ 25% | Cold start |
|---|---|---|---|---|---|---|
| Laptop CPU, PyTorch FP16 | | | | | n/a | n/a |
| Laptop CPU, ONNX tuned | | | | | n/a | n/a |
| Laptop CPU, INT4 | | | | | n/a | n/a |
| Colab T4, AWQ container | | | | | | |
| HF endpoint | | | | | | |
| RunPod serverless | | | | | | |
| Cloud endpoint | | | | | | |
| Commercial API | | | | | n/a | |

**Every row is a measurement you took.**

Row one is where you started in module 1 — a slow model on a laptop and a stopwatch. Row seven is a
monitored production endpoint on a hyperscaler. Everything between is the course.

> **This table is the capstone's central artifact.** It is also the thing you will use
> professionally: the next time someone asks whether to quantize, or whether to self-host, or which
> platform to deploy to, this is the shape of the answer.

Look across it and answer three questions for yourself:

- Which single change produced the biggest throughput improvement?
- Which deployment is cheapest at 25% utilization, and does that change at 5%?
- Where is the largest gap between what you expected and what you measured?

## Teardown

> **💰 Required.**
>
> - [ ] **Delete the endpoint** — this is the thing that bills per hour
> - [ ] Delete the endpoint configuration
> - [ ] Delete the registered model
> - [ ] Delete the image from the container registry (or keep it — registry storage is cheap, but
>       decide deliberately)
> - [ ] Delete any weights uploaded to object storage
> - [ ] Check for orphaned resources: network interfaces, log groups with retention set to
>       "never expire"
> - [ ] Open the billing console and confirm charges have stopped
> - [ ] **Also confirm** that everything from modules 6 and 7 is still destroyed
>
> That last item catches the most expensive mistake in this course: something left running three
> modules ago that nobody has looked at since.

## Key takeaways

- You deployed to a hyperscaler with **least-privilege IAM**, autoscaling, and a working dashboard
- **Production cold start is longer** than the managed platforms', and you measured the difference
- The same benchmark harness measured your laptop and your production endpoint — which is what
  makes the comparison valid
- **Every deployment in the course is now in one table**, measured identically
- Tear down, confirm, and check the earlier modules too

## What's next

One thing remains: using all of it to make a decision, and defending that decision with the numbers
you took.
