# Lesson 6.3 — Getting a GPU, and Proving You Have One

**Module 6: Containerized Local Serving** · 11 minutes · Colab + Hugging Face

---

## Introduction

Two things in this lesson. Getting a GPU you do not own, and — the part that catches people —
proving your runtime is actually using it.

The second is not paranoia. **Silent CPU fallback** is a real failure mode: everything starts,
everything answers correctly, and it runs fifty times slower than it should. Nothing errors. If you
benchmark without checking, you produce a plausible-looking number and a completely wrong
conclusion.

## Two GPUs, two purposes

This course uses two, and the split is deliberate:

| | **Google Colab** | **Hugging Face Inference Endpoints** |
|---|---|---|
| Cost | Free | ~$0.50–1.00/hour |
| Setup | Two clicks | Account, payment method, configuration |
| Docker | **No** | Yes, custom images |
| Good for | Measuring GPU behaviour | Real managed deployment |
| Used in | Modules 3, 6, 8 fallback | Modules 6, 7, 8 |

> **Colab cannot run Docker.** There is no daemon and no privileged access.
>
> This is why module 6's lab has two tracks. **Container engineering — Dockerfiles, layer caching,
> weight strategies, health and readiness — is entirely testable on CPU, locally.** GPU behaviour
> needs a GPU. They are separate exercises because they have to be.
>
> The container you build locally is the same artifact you deploy to Hugging Face. Nothing is lost
> by testing it on CPU first; a container that works on CPU and fails on GPU fails for reasons this
> lesson teaches you to diagnose.

---

## Colab: the free GPU

**Runtime → Change runtime type → Hardware accelerator → T4 GPU → Save.**

That is the setup. No payment method, no quota request, no instance to provision — which is
precisely why it is the right tool for measuring GPU behaviour while learning.

The T4 gives you about 15 GB of VRAM. Size against it with module 1's arithmetic:

```
Qwen2.5-1.5B, FP16, 4,096 context, 32 sequences
  weights   3.08 GB
  KV cache  28 KB × 4,096 × 32 ≈ 3.6 GB
  headroom  ~2 GB
  total     ≈ 8.7 GB          → comfortable on 15 GB
```

**What Colab costs you** is not money but **compute-unit allowance**, and running out means losing
GPU access for a while. The discipline is identical to a paid instance:

> **Runtime → Disconnect and delete runtime** when you finish.
>
> Closing the browser tab does **not** release the GPU. The runtime keeps consuming your allowance
> until it idles out roughly 90 minutes later.

Colab's filesystem is also **ephemeral**. A disconnect wipes everything in `/content`. Copy results
into your local `results.md` as you go, not at the end.

---

## Hugging Face Inference Endpoints: the real thing

This is the first environment in the course that bills actual money. Full setup is in
`assets/lab-environments.md`; here is what matters conceptually.

**You supply a container image** — the one you build in this module — and the platform runs it
behind a managed HTTPS URL with autoscaling and monitoring attached. That is the whole value
proposition: you keep control of the engine and the weights, and hand over the operations.

### The three states, and what each costs

| State | Meaning | Billing |
|---|---|---|
| **Running** | Serving requests | **Yes** |
| **Scaled to zero** | Auto-slept after the idle timeout | No |
| **Paused** | You stopped it manually | No |

> **💰 Pause the endpoint whenever you stop working.**
>
> One click. Billing stops. The entire configuration is preserved — instance type, scaling settings,
> custom image, environment variables — and **Resume** brings the same endpoint back at the same URL
> in a few minutes.
>
> **Scale-to-zero is not a substitute.** It only sleeps after the idle timeout, so an endpoint you
> stop using at 17:00 still bills until 17:15. That is small over a course. The habit is what
> matters, because the day you misconfigure the timeout — or set minimum replicas to 1 and forget —
> pausing is what saves you.

**Delete** removes the configuration entirely. Use it when you finish the course, not between
sessions.

### Configure it for the labs

- **Security: Protected.** Requires your token. Public means anyone with the URL can call it and you
  pay for their calls
- **Minimum replicas: 0**, with a 15-minute scale-to-zero timeout. Cheapest, and it is what module 7
  measures cold starts against
- **Instance: the smallest GPU tier.** Your arithmetic above says 8.7 GB, so a T4-class 16 GB
  instance is right
- **Region: note which one.** Module 7 measures this endpoint, and network round-trip time is part
  of TTFT

---

## GPU passthrough — the container case

You will not exercise this on Colab, but you need to understand it, because it is how your container
gets a GPU on any platform that runs containers — including Hugging Face.

Three layers must line up:

| Layer | Where it lives | What it does |
|---|---|---|
| **Driver** | Host | Talks to the physical GPU |
| **Container toolkit** | Host | Exposes the GPU into containers |
| **CUDA runtime** | Container | Libraries your code calls |

The toolkit is the bridge. On a machine you manage yourself, the container needs an explicit flag:

```bash
docker run --gpus all -p 8000:8000 inference-server
```

**There is no automatic GPU access.** Omit the flag and the container starts, runs, and quietly uses
the CPU.

On Hugging Face this plumbing is handled for you — you choose a GPU instance type and the platform
wires it up. What remains your responsibility is **verifying it worked**, which is the same check
either way.

---

## Verification

> **The rule: verify from inside the runtime that will do the work — not from the host, and not from
> the platform's console.**

**Check one — the GPU is visible:**

```python
!nvidia-smi
```

You should see the device and its memory. In a container: `docker run --rm --gpus all <image>
nvidia-smi`.

**Check two — your framework can use it:**

```python
import torch
print(torch.cuda.is_available(), torch.cuda.get_device_name(0))
```

Expected: `True Tesla T4`.

**Both checks are necessary.** A GPU can be visible to `nvidia-smi` and unusable by your framework
because of a CUDA version mismatch between the container and the host driver — lesson 6.1's
compatibility trap. Only the second check catches it.

## What silent fallback looks like

Run the container without `--gpus all`:

```
$ docker run -p 8000:8000 inference-server
INFO: Loading model...
INFO: Model loaded.
INFO: Uvicorn running on http://0.0.0.0:8000
```

No error. No warning. It starts, accepts requests, and returns correct answers.

Then benchmark it:

```
with GPU:      ~340 tokens/sec
without GPU:     ~7 tokens/sec
```

Nearly fiftyfold, and the only symptom is that it is slow. Without the check — or if you assumed a
slow result meant the model was heavy — you would ship a CPU deployment on a GPU bill.

This is why module 5's diagnostic discipline matters. **A throughput number far below what the
hardware should deliver is a signal, not an acceptable result.**

---

## Practice

### 1. Size the instance

Using module 1's arithmetic:

**a)** What VRAM for Qwen2.5-1.5B, FP16, 4,096 context, batch 16? Does it fit a T4?
**b)** What about a 7B model, same settings? (32 layers, 8 KV heads, head dim 128)

<details>
<summary>Answers</summary>

**a)**
```
weights   3.08 GB
KV        28 KB × 4,096 × 16 ≈ 1.8 GB
headroom  ~2 GB
total     ≈ 6.9 GB        → fits a 15 GB T4 comfortably
```

**b)**
```
weights   7e9 × 2 = 14 GB
KV/token  2 × 32 × 8 × 128 × 2 = 131,072 bytes = 128 KB
KV        128 KB × 4,096 × 16 ≈ 8.4 GB
headroom  ~2 GB
total     ≈ 24.4 GB       → does NOT fit a T4, and not a 24 GB card either
```

The 7B answer is the useful one. Options: quantize to INT8 (weights drop to 7 GB, total ~17.4 GB —
fits a 24 GB card), reduce batch size, or reduce context length.

**This is what module 1 promised: arithmetic that decides what you rent.**
</details>

### 2. Diagnose

Your endpoint answers requests and produces **3 tokens/sec** on a GPU instance you are paying for.

<details>
<summary>Answer</summary>

**It is almost certainly running on CPU.** A GPU instance serving a 1.5B model should produce
hundreds of tokens per second.

Check in this order:

1. **`torch.cuda.is_available()` inside the running container.** Fastest and most definitive
2. **The instance type** — did you actually select a GPU tier, or a CPU one?
3. **`nvidia-smi` inside the container** — is the device visible at all?
4. **CUDA version compatibility** between your image and the platform's driver — lesson 6.1

You diagnosed this from a throughput number alone, with no error message. That is module 5's
bottleneck reasoning applied to a deployment problem.
</details>

### 3. Cost reasoning

At **$0.60/hour**:

**a)** You work for two hours and pause the endpoint. Cost?
**b)** You forget to pause, and it runs for a week.
**c)** State the operational rule in one sentence.

<details>
<summary>Answers</summary>

**a)** `2 × $0.60 = $1.20`

**b)** `168 hours × $0.60 = $100.80`

**c)** **You are billed for the endpoint running, not for you using it — so pause when you stop
working and delete when you are done.**

The second number should be uncomfortable. It is more than ten times the course's entire stated
budget, spent on a machine that did nothing.

Note that scale-to-zero would have saved you here **if configured** — an endpoint with minimum
replicas 0 sleeps after the idle timeout. But an endpoint with minimum replicas 1, or a
misconfigured timeout, bills continuously. Pausing does not depend on getting the configuration
right.
</details>

---

## Key takeaways

- **Colab is free and cannot run Docker.** Container work is local; GPU measurement is on Colab
- **Disconnect and delete the Colab runtime** when finished — closing the tab does not release it
- Colab's filesystem is ephemeral; copy results out as you go
- **Pause Hugging Face endpoints when you stop working.** One click, billing stops, configuration
  preserved
- Scale-to-zero helps but is not a substitute for pausing
- **Driver on the host, toolkit on the host, CUDA runtime in the container** — `--gpus all` is
  explicit and never automatic
- **Always verify from inside the runtime**, with both `nvidia-smi` and the framework's device query
- **Silent CPU fallback looks like success and is ~50× slower**

> **💰 Pause any endpoint and delete your Colab runtime before moving on.**

## What's next

You have a GPU and you can prove it. One thing remains before this container is deployable anywhere:
it must be able to tell an orchestrator when it is ready to serve.

Because for the first several minutes of its life, it is not — and getting that wrong causes outages
during routine deployments.
