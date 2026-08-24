# Lesson 7.3 — Pods, Serverless, and Cold Starts

**Module 7: Hosted and Rented GPU Deployment** · 13 minutes · Hugging Face

---

## Introduction

Renting a GPU directly is the cheapest way to get one. It comes in two shapes, and choosing between
them is not about the hourly rate.

Then: cold starts. Module 6 introduced them as an engineering problem. This lesson decomposes them
into three parts with three different fixes — and every fix turns out to be something you already
built for another reason.

> **💰 Expected cost for this lesson: $1–3.** Both deployments must be destroyed at the end.

## Two rental shapes

### Persistent pods

You rent a GPU by the hour. It exists until you destroy it. You run your container, manage the
process, and expose the port.

**Cheapest per GPU-hour.** You pay for every hour whether traffic arrives or not.

**Fits:** steady, predictable traffic where utilization is high enough that always-on capacity is
efficient.

### Serverless workers

You supply a container image and a handler. The platform runs instances on demand, scales with
load, and scales to zero. You pay **per second of execution**.

**More expensive per unit of compute.** You pay for essentially nothing when idle.

**Fits:** sporadic or spiky traffic where always-on capacity would idle most of the time.

### Choosing

The dividing question is **not** which is cheaper per hour — the pod always is.

> **The question is: what fraction of the hours would you actually use?**
>
> Below roughly 20–30% utilization, serverless usually wins despite the per-second premium. Above
> it, the pod does.
>
> Treat that threshold as approximate and derive it yourself from current prices. The *reasoning*
> is what transfers.

## Cold starts, decomposed

A cold start is three things happening in sequence, and they have three different fixes.

| Component | What happens | How to reduce it |
|---|---|---|
| **Container pull** | Image fetched to the worker | Smaller image (lesson 6.1); platform image caching |
| **Weight load** | Model read into VRAM | Bake weights in or use a cached volume (6.2); **smaller quantized weights (module 4)** |
| **Engine warmup** | Kernels compiled, buffers allocated, first inference | Warmup in the readiness check (6.4); **lower graph optimization level (module 2)** |

Look at that right column carefully.

> **Every mitigation is something this course already taught you, for a different reason.**
>
> **Module 4's quantization** was sold as a speed and memory win. Here it is also a cold-start win:
> a 0.77 GB model loads roughly four times faster than a 3.08 GB one. Weight load is usually the
> largest component, so this is often the single most effective fix.
>
> **Module 2's optimization-level trade** — load time versus run speed — now has a price attached.
> For a scale-to-zero deployment paying that load cost on every cold start, the answer may
> genuinely flip to a lower optimization level.
>
> **Module 6's image-size discipline** was framed as tidiness. It is pull time, and pull time is
> latency someone experiences.

This is where the course's parts visibly connect. Three modules taught for three separate reasons
converge on one operational problem.

## Platform mitigations

- **Cached images** — the platform keeps your image on the worker, eliminating most pull time on
  subsequent cold starts
- **Cached volumes** — model weights persist between invocations, which is what makes the
  download-at-startup strategy from lesson 6.2 viable in production
- **Warm pools** — keep N workers alive, at cost. A warm pool of 1 is the middle position between
  scale-to-zero and always-on

## Who actually experiences a cold start

This is the question that decides whether scale-to-zero is acceptable, and the answer is not what
people expect.

**It depends on traffic *shape*, not traffic volume.**

Consider two services, both receiving 50 requests per day, with a 5-minute idle timeout:

**Bursty traffic** — all 50 requests arrive in a 20-minute window each afternoon.
The first request pays the cold start. The remaining 49 arrive while the worker is warm.
**1 in 50 users affected — 2%.**

**Evenly spread traffic** — one request roughly every 29 minutes, around the clock.
Every request arrives after the 5-minute timeout has expired, so every request finds a cold worker.
**50 in 50 users affected — 100%.**

Same daily volume. Same configuration. **A fiftyfold difference in how many people wait two
minutes for an answer.**

> And note what would happen if you reported this as an average latency: the bursty service and the
> spread service would look very different, but within the spread service, an average would tell
> you every request is slow — while within the bursty service, an average would hide the one
> genuinely terrible experience among 49 fast ones.
>
> This is module 1, lesson 1.3 — report percentiles, not means — arriving with real money attached.

## Deploying to both

**A persistent pod:**

1. Provision a GPU pod (module 6's process — you have done this)
2. Run your container with `--gpus all`
3. Expose port 8000 through the platform's proxy
4. Call it with the module 5 harness

**A serverless worker:**

Serverless platforms typically expect a **handler** — a function they invoke per request — rather
than a long-running HTTP server. So your OpenAI-compatible server needs a thin wrapper:

```python
import runpod

# Loaded once when the worker starts, reused across invocations.
# This is the cost a cold start pays.
engine = load_vllm_engine(os.environ["MODEL_ID"])


def handler(job):
    """Invoked per request. The engine is already warm."""
    request = job["input"]
    result = engine.generate(
        request["prompt"],
        max_tokens=request.get("max_tokens", 256),
    )
    return {"output": result}


runpod.serverless.start({"handler": handler})
```

The structure is the point: **module-level initialization is what a cold start pays for, and the
handler is what a warm request costs.** Anything you can move out of the handler and into
initialization is paid once per worker rather than once per request.

> **⚠️ Verify the current interface**
>
> Whether the platform requires a handler wrapper or can run an HTTP server image directly has
> changed before and may change again. Check the current documentation — if it accepts your module
> 6 image unmodified, this step gets much simpler.

## Measuring a cold start properly

1. Deploy with scale-to-zero
2. Send one request to confirm it works
3. **Wait past the idle timeout** — genuinely wait, do not guess
4. Send one request and measure end to end
5. Immediately send another and measure — that is your warm number
6. Repeat three times and take the median; cold starts are noisy

Then get the breakdown from the platform's logs: pull, load, warmup. If the logs give you
timestamps for each phase, you know which of the three fixes to reach for.

## Practice

### 1. Choose a shape

Pod or serverless, with the utilization estimate that decides it:

**a)** Steady 10 requests/second, all day.
**b)** 500 requests concentrated in one hour each day.
**c)** 50 requests scattered evenly across 24 hours.

<details>
<summary>Answers</summary>

**a) Pod.** Ten requests/second is continuous load — utilization near 100%. Serverless would charge
a per-second premium for compute you are using every second anyway. This is the pod's best case.

**b) Either, and it depends on the hour.** One active hour out of 24 is ~4% utilization, which
argues strongly for serverless. But 500 requests in one hour is meaningful concurrency, and if they
arrive in a burst you may want several workers. Serverless with a suitable maximum handles this
well; a pod sized for the peak idles 23 hours a day.

**c) Serverless — with a caveat.** Utilization is negligible, so the pod is clearly wasteful. But
this is exactly the evenly-spread pattern above: **every request would hit a cold start.** The
honest answer is serverless *plus* a cold-start mitigation — a longer idle timeout, or a warm pool
of one if the cold start is unacceptable, at which point you should compare that cost against a
small pod.
</details>

### 2. Attack a cold start

Given this breakdown, rank your mitigations and estimate each one's effect:

```
container pull   45 s
weight load      90 s
engine warmup    20 s
total           155 s
```

<details>
<summary>Answer</summary>

**1. Weight load — 90 s, the largest component.** Quantize to INT4: weights drop from 3.08 GB to
0.77 GB, so load time should fall roughly proportionally, to around **25 s**. Saves ~65 s. Also
check whether the platform can cache weights on a volume, which could reduce this to near zero on
subsequent cold starts.

**2. Container pull — 45 s.** Enable platform image caching if available (potentially near zero
after the first pull). Failing that, shrink the image using lesson 6.1's techniques — a `runtime`
base instead of `devel` can halve it. Saves perhaps **20–40 s**.

**3. Engine warmup — 20 s, the smallest and cheapest to address.** Lower the graph optimization
level, or accept it. Saves maybe 10 s.

**Combined estimate:** 155 s → roughly **50–60 s**, with quantization doing most of the work.

The ordering rule from module 5 applies unchanged: **measure, then attack the largest component
first.**
</details>

### 3. Estimate user impact

Idle timeout 5 minutes, cold start 155 seconds. Same daily volume of 200 requests.

What fraction of users hits a cold start under **bursty** versus **evenly spread** traffic?

<details>
<summary>Answer</summary>

**Bursty** — 200 requests in a two-hour window. One cold start at the beginning; the rest arrive
warm. Roughly **0.5%** of users.

**Evenly spread** — 200 requests across 24 hours is one every 7.2 minutes, which exceeds the
5-minute timeout. Essentially **100%** of users.

Two orders of magnitude apart, from identical volume and identical configuration.

**The actionable insight:** if your traffic is evenly spread and sparse, either extend the idle
timeout past your inter-request gap, or keep a warm pool. Scale-to-zero saves nothing if you are
paying a 155-second penalty on every single request.
</details>

## Key takeaways

- **Pods are cheaper per hour and always billing; serverless costs more per second and scales to
  zero**
- **Utilization decides between them**, not the hourly rate — the crossover is around 20–30%
- **Cold start = pull + load + warmup**, each with a distinct mitigation
- Quantization, small images, and warmup checks are cold-start levers you already built for other
  reasons
- Weight load is usually the largest component, which makes quantization the highest-leverage fix
- **Traffic shape, not volume, determines how many users experience a cold start** — the same
  volume can affect 0.5% or 100%

## What's next

You now have four ways to run the same model, with wildly different bills.

Time to compute what each actually costs per million tokens — using your own measured throughput,
not a vendor's number — and discover which term in that formula actually dominates.
