# Lesson 7.2 — Hugging Face Inference Endpoints

**Module 7: Hosted and Rented GPU Deployment** · 12 minutes · Hugging Face

---

## Introduction

The managed end of the spectrum. You choose a model, a machine size, and a scaling policy, and
you get an HTTPS URL. Everything between those two things is somebody else's problem.

This lesson covers the concepts that transfer — sizing, autoscaling, scale-to-zero, custom
containers — because they reappear on every platform in modules 7 and 8 with different names.

> **💰 GPU endpoints bill per hour of uptime.** Expected cost for this lesson: **$1–3**.
>
> An endpoint left **Running** after the lab bills continuously and looks like nothing is happening,
> because nothing is happening — you are paying for a GPU to idle.
>
> **Pause it when you stop working.** One click, billing stops, and the whole configuration is
> preserved. Full setup and cost-control detail is in `assets/lab-environments.md`.

## The deployment path

Four decisions:

1. **Which model** — a repository, or your own container image
2. **Which hardware** — instance tier, sized by arithmetic
3. **Scaling policy** — minimum and maximum replicas
4. **Access control** — public, token-protected, or network-restricted

Then the platform builds it and serves it behind a stable URL.

## Instance sizing

Same arithmetic as module 1. Weights, plus KV cache, plus headroom.

The right size is **the smallest tier that meets your latency target at your peak concurrency** —
which is a measurement, not a guess. You have the measurement: module 5's saturation curve told you
what concurrency your configuration sustains, and module 6 told you what it delivers on GPU.

Bigger instances cost more per hour and serve more concurrency. Over-provisioning wastes money
continuously; under-provisioning fails at peak. The arithmetic is how you avoid both.

## Autoscaling and scale-to-zero

You set a **minimum** and **maximum** replica count, and a scaling signal.

**Minimum above zero** means always-on capacity — and always-on billing. No cold starts. Someone is
always paying for a GPU whether or not anyone is using it.

**Minimum of zero** — scale-to-zero — means no traffic, no instances, **no cost**. The first
request after an idle period pays a full cold start, potentially minutes.

That is the central trade of this module:

> Scale-to-zero eliminates idle cost and imposes a cold start on some fraction of your users.
>
> **Which fraction depends on your traffic shape, not just your traffic volume.** Lesson 7.3
> quantifies this.

## Custom containers

The default container is convenient and generic. It will serve your model.

Supplying **your own image** — the one from module 6 — gives you:

- vLLM with your configuration, including the settings you tuned in module 3
- Your quantized weights from module 4
- Your readiness endpoint from module 6
- Portability: the same image deploys here, on RunPod, and on any hyperscaler in module 8

This course takes the custom container path, because it connects modules 6, 7, and 8 into a single
artifact. It is also the low-lock-in choice, which module 8 will name explicitly as a design
decision rather than an accident.

## Access control

Endpoints can be public, protected by a bearer token, or restricted to a private network.

> **⚠️ Check the default rather than assuming it**
>
> The default is not always the most restrictive option, and an endpoint serving your fine-tuned
> model to the open internet is both a cost problem and a security one.

## Deploying

The concepts above are stable. The console is not, so here is what to configure rather than what to
click.

**Deploying from a repository:**

1. Select `Qwen/Qwen2.5-1.5B-Instruct`
2. Choose an instance tier — justify it with your sizing arithmetic
3. Set minimum replicas 0, maximum 1 for this lab
4. Set an idle timeout (15 minutes is a common default)
5. Set access to token-protected
6. Deploy, and watch the state transitions

**You will recognize those state transitions.** *Initializing* → *building* → *running*. The gap
between "the instance exists" and "the endpoint answers" is exactly module 6's liveness/readiness
distinction, now visible in someone else's control plane. Note how long it takes.

## Stopping an endpoint: three mechanisms, three purposes

This is the part that decides whether the course costs you $5 or $500, so learn all three.

| | Use it when | Preserves config | Restart |
|---|---|---|---|
| **Scale-to-zero** | Between requests during a lab | Yes | Automatic, pays a cold start |
| **Pause** | You are done for the session | Yes | One click, few minutes |
| **Delete** | You are done with the course | **No** | Full recreation |

**Scale-to-zero** is automatic. With minimum replicas 0 and a 15-minute idle timeout, the endpoint
sleeps on its own and stops billing. The next request wakes it and pays a cold start — which lesson
7.3 decomposes and lesson 7.4 measures.

**Pause** is manual and immediate. **Endpoint page → Pause.** Billing stops at once, and everything
is preserved: instance type, scaling settings, custom image, environment variables. **Resume** brings
the same endpoint back at the same URL in a few minutes.

That matters because the natural rhythm of this course is to work for an hour, stop, and come back
tomorrow. Deleting and recreating means redoing the configuration each time. Pausing means clicking
resume.

**Delete** removes the configuration entirely. Use it when you finish the course.

> **⚠️ Scale-to-zero is not a substitute for pausing.**
>
> It only sleeps *after* the timeout, so an endpoint you stop using at 17:00 still bills until 17:15.
> Trivial over one course.
>
> The habit is not trivial. The day you set minimum replicas to 1 for a latency test and forget, or
> misconfigure the timeout, scale-to-zero saves you nothing and pausing saves you everything.
> **Pausing does not depend on having got the configuration right.**

**Check your spend** at **Settings → Billing** at the end of every session — not because it is likely
to be wrong, but because confirming that a bill stopped is the habit that catches the resource you
forgot about.

**Then calling it:**

```python
from openai import OpenAI

client = OpenAI(
    base_url="https://<your-endpoint>.endpoints.huggingface.cloud/v1",
    api_key=os.environ["HF_TOKEN"],
)

response = client.chat.completions.create(
    model="Qwen/Qwen2.5-1.5B-Instruct",
    messages=[{"role": "user", "content": "Hello"}],
    max_tokens=50,
)
```

Same code as module 3, different base URL. That is the compatibility point paying off — and it is
why your module 5 harness can measure this endpoint without modification.

**Deploying your own image:** point the endpoint at your registry image instead of a repository,
and supply the port and any environment variables. The API surface stays identical while the engine
underneath becomes yours.

> **⚠️ Pricing changes**
>
> Instance tier names and hourly rates change. Look up the current rate when you do the exercises
> and **write down the date alongside the number** — lesson 7.4 builds a cost table, and an undated
> price becomes wrong silently.

## Case study: the other deployment path

Everything above assumes the custom-container path this course takes. The other option named at the
top of this lesson — pointing an endpoint straight at a model repository — is real and common,
especially for models already distributed pre-quantized in GGUF format for `llama.cpp`.

`assets/case-study-gguf-endpoint.md` walks that path end to end on a real, much larger model (27B
parameters, on a 24 GB A10G) — including an out-of-memory failure and the diagnostic order that
resolved it. It is optional reading, not a required lab, and it reuses the same memory arithmetic
this lesson's sizing exercise does.

## Practice

### 1. Size it

You need to serve Qwen2.5-1.5B at **20 concurrent requests** with **2,048-token contexts**.

Determine the required VRAM, then pick the smallest tier that fits with sensible headroom. State
the headroom you left and why.

<details>
<summary>Answer</summary>

```
weights    3.08 GB
KV cache   28 KB × 2,048 × 20 ≈ 1.15 GB
subtotal   4.23 GB
headroom   ~2 GB for activations, fragmentation, and traffic above plan
total      ≈ 6.2 GB
```

A **16 GB tier** is comfortable and leaves substantial room to raise concurrency later. A 12 GB
tier also works.

**On headroom:** 2 GB is roughly 30% above the calculated need. Less than about 20% and a traffic
spike or an unusually long conversation pushes you into out-of-memory errors, which fail requests
rather than merely slowing them. The asymmetry matters — running slightly over-provisioned costs
money, running slightly under-provisioned costs availability.
</details>

### 2. Configure autoscaling

For two traffic patterns:

**a)** Internal tool, used during office hours only, Monday to Friday.
**b)** Consumer app with unpredictable spikes.

<details>
<summary>Answers</summary>

**a) Minimum 0, maximum 2, idle timeout 15–30 minutes.**

Office-hours traffic means roughly 40 of 168 weekly hours are active — under 25% utilization. With
minimum 1 you would pay for 168 hours to use 40. Scale-to-zero means the first user each morning
pays a cold start and everyone after them does not, because the idle timeout keeps it warm through
the working day.

**b) Minimum 1, maximum high, aggressive scaling.**

Unpredictable spikes and consumer users are the worst case for cold starts — a spike arriving
during an idle window means many users hit a cold start simultaneously. Keeping one replica warm
costs continuously but guarantees that the first request of a spike is fast, and the autoscaler
handles the rest.

Minimum 1 is a **warm pool of size one** — the middle position between scale-to-zero and full
always-on, and frequently the right production answer.
</details>

### 3. Estimate monthly cost

At **$0.80/hour** for your chosen tier, estimate monthly cost for both configurations above.

<details>
<summary>Answer</summary>

**a) Office hours with scale-to-zero:** roughly 40 active hours/week × 4.3 weeks ≈ 172 hours/month.
`172 × $0.80 ≈ $138/month`

**b) Always-on minimum 1:** `730 hours × $0.80 ≈ $584/month`, plus whatever the spikes add.

A **4.2× difference** from a single configuration setting.

Notice where the saving comes from. **It is not a cheaper machine — it is the same machine at
higher utilization.** You paid for 172 hours of GPU and used approximately 172 hours of GPU.

That observation is the foundation of lesson 7.4's cost arithmetic, where utilization turns out to
matter more than the hourly rate does.
</details>

## Key takeaways

- Managed endpoints: choose a model, a size, and a scaling policy; receive a stable URL
- **Size from arithmetic plus measured concurrency**, and leave 20–30% headroom
- **Scale-to-zero** eliminates idle cost and imposes cold starts on some users
- A **warm pool of one** is the middle position and often the right production answer
- Custom containers let you bring your own engine, your quantized weights, and your readiness check
- Check the access-control default rather than assuming it
- **Billing is per hour of uptime — pause between sessions, delete at the end of the course**
- Scale-to-zero, pause, and delete are three different tools; pausing is the one that does not
  depend on your configuration being right

## What's next

Managed endpoints hide the machine from you. The other model — renting the machine directly — is
cheaper and hands the responsibility back.

Both force the same decision about what happens when nothing is running, and that decision has a
price you can calculate.
