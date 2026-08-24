# Lab Environments

**Read this before module 3.** It covers the four places labs run, how to set each one up, and —
most importantly — **how to stop each one costing you money.**

---

## The four environments

| Environment | Used in | Hardware | Cost | Docker? |
|---|---|---|---|---|
| **Your laptop** | Modules 1–2, 4–5 | CPU | Free | Yes |
| **Local Docker** | Modules 3, 6 | CPU | Free | — |
| **Google Colab** | Modules 3, 6, 8 | GPU (T4) | Free tier | **No** |
| **Hugging Face Inference Endpoints** | Modules 6, 7, 8 | GPU | ~$0.50–1.00/hr | Yes (custom image) |

Two things to understand up front, because they shape every lab from module 3 onward:

> **Colab cannot run Docker.** There is no Docker daemon and no privileged access. Anything
> involving containers runs on your laptop; anything involving a GPU runs on Colab or Hugging Face.
>
> **This is why the labs are split.** Container engineering — Dockerfiles, layer caching, weight
> strategies, health and readiness — is entirely testable on CPU. GPU behaviour needs a GPU. The
> two are separate exercises because they have to be.

---

## Environment 1 — Local Docker (CPU)

Used for module 3's serving lab and all of module 6's container engineering.

**Why Docker rather than a local install:** vLLM's CPU build is awkward to install directly, and it
fails differently on Windows, macOS, and Linux. A container gives everyone a known-good environment
with one command. This is not a workaround — it is the same reason production uses containers.

### Setup

Install **Docker Desktop** (Windows, macOS) or **Docker Engine** (Linux) from docker.com.

Verify:

```bash
docker --version
docker run --rm hello-world
```

**Allocate enough memory.** Docker Desktop defaults to a limit that is too small for a 1.5B model.

- **Docker Desktop → Settings → Resources → Memory: at least 8 GB**
- Disk: at least 20 GB free

On Linux the container uses host memory directly, so no configuration is needed.

### Running the CPU serving container

```bash
docker run --rm -it \
    -p 8000:8000 \
    -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
    vllm/vllm-openai:latest \
    --model Qwen/Qwen2.5-1.5B-Instruct \
    --device cpu \
    --max-model-len 4096 \
    --dtype float32
```

Three flags worth understanding:

- **`-v ... huggingface`** mounts your existing model cache into the container, so it does not
  re-download the 3 GB you already have. This is lesson 6.2's "mount as a volume" strategy, used
  for real
- **`--device cpu`** selects the CPU backend
- **`--dtype float32`** — CPU support for FP16 is limited; float32 is slower but reliable. Note this
  in your results file, because it means the CPU container's numbers are **not** directly comparable
  to your module 1 FP16 baseline

> **⚠️ It will be slow.** Expect single-digit tokens per second. That is expected and not a
> misconfiguration. Module 3's findings are about the *shape* of the throughput and latency curves,
> which reproduce fine at low absolute speed.

### Cost control

None needed. It runs on your machine and stops when you stop it.

```bash
docker ps                    # what is running
docker stop <container-id>   # stop it
docker system prune          # reclaim disk from stopped containers and dangling images
```

The `--rm` flag in the command above removes the container automatically on exit.

---

## Environment 2 — Google Colab (free GPU)

Used wherever a lab needs a real GPU: module 3's GPU comparison, module 6's GPU verification and
benchmarking, and module 8's fallback path.

### Setup

1. Go to **colab.research.google.com** and sign in with a Google account
2. **File → New notebook**
3. **Runtime → Change runtime type → Hardware accelerator → T4 GPU → Save**

That is the whole setup. No payment method, no quota request, no instance to provision.

Verify you actually got a GPU — this is module 6, lesson 6.3's discipline applied here:

```python
!nvidia-smi
```

```python
import torch
print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0))
```

Expected: a T4 with about 15 GB of VRAM, `True`, and `Tesla T4`.

> **If `torch.cuda.is_available()` is `False`**, you did not change the runtime type, or the change
> did not take effect. Re-check Runtime → Change runtime type, then **Runtime → Restart runtime**.
>
> Do not proceed. Everything you measure would be CPU numbers wearing a GPU label — exactly the
> silent fallback module 6 warns about.

### Installing vLLM on Colab

```python
!pip install -q vllm
```

Then run the server in the background and tunnel to it, or use vLLM's Python API directly. The
Python API is simpler for benchmarking and avoids port-forwarding complications:

```python
from vllm import LLM, SamplingParams

llm = LLM(model="Qwen/Qwen2.5-1.5B-Instruct", max_model_len=4096)
params = SamplingParams(temperature=0, max_tokens=128)

outputs = llm.generate(["Explain KV caching in two sentences."], params)
print(outputs[0].outputs[0].text)
```

`llm.generate()` accepts a **list** of prompts and batches them internally — which is exactly the
continuous batching from module 3, and it is how you drive the concurrency sweep.

### What Colab's free tier gives you and takes away

| | Free tier |
|---|---|
| GPU | T4, ~15 GB VRAM |
| Session limit | Up to ~12 hours, typically less |
| Idle disconnect | ~90 minutes of inactivity |
| Usage limits | Dynamic — heavy use can temporarily restrict GPU access |
| Filesystem | **Ephemeral.** `/content` is wiped when the runtime ends |

Three practical consequences:

**Save your results as you go.** A disconnect loses everything in the runtime. Copy numbers into
your local `results.md` immediately rather than at the end of a session.

**Expect to re-install and re-download.** Each new runtime starts clean: `pip install vllm` again,
download the model again. Budget 5–10 minutes at the start of each session.

**Mount Drive if you want persistence:**

```python
from google.colab import drive
drive.mount('/content/drive')
# then save to /content/drive/MyDrive/...
```

### Cost control

Free tier costs nothing in money. It costs **compute-unit allowance**, and exhausting it means
losing GPU access for a period.

**When you finish a lab:**

> **Runtime → Disconnect and delete runtime**

This releases the GPU immediately. Simply closing the browser tab does **not** — the runtime keeps
running and keeps consuming your allowance until it idles out ~90 minutes later.

Get into the habit now. It is the same discipline as pausing a paid endpoint, with your GPU
allowance in place of your credit card.

**Colab Pro** (~$10/month) gives longer runtimes, priority access, and better GPUs. Not required for
this course.

---

## Environment 3 — Hugging Face Inference Endpoints

Used in modules 6, 7, and 8 for real managed deployment. **This is the only environment in the
course that bills real money.**

You already have a Hugging Face account. You will need a **payment method** added before you can
create a GPU endpoint.

### Getting your token

1. **huggingface.co → your avatar → Settings → Access Tokens**
2. **Create new token**, type **Write** (needed to push custom container images)
3. Copy it — it is shown once

Store it as an environment variable, never in a file you might commit:

```bash
# macOS / Linux
export HF_TOKEN="hf_..."

# Windows PowerShell
$env:HF_TOKEN = "hf_..."
```

```python
# In Colab, use the secrets panel (key icon in the left sidebar), then:
from google.colab import userdata
token = userdata.get('HF_TOKEN')
```

> **⚠️ Never bake this into a container layer.** Module 6, lesson 6.2 explains why: a secret written
> into an image layer stays in the image permanently, and deleting it in a later layer does not
> remove it.

### Creating an endpoint

Go to **ui.endpoints.huggingface.co** and select **New endpoint**.

The decisions, and how to make them:

**1. Model repository or custom container**

- **Model repository** — point it at `Qwen/Qwen2.5-1.5B-Instruct`. Simplest; the platform picks a
  serving container for you
- **Custom container** — supply your own image. This is what module 6 builds, and it is the path
  the course takes from module 7 onward, because it gives you your own vLLM configuration and your
  own quantized weights

**2. Cloud provider and region**

Pick a region close to you. **Write it down** — module 7 measures this endpoint, and the round-trip
network latency is part of TTFT. Comparing a remote TTFT against a local one without accounting for
the network is the unstated-conditions error module 5 warns about.

**3. Instance type**

Size it with module 1's arithmetic:

```
weights + (KV bytes per token × max_model_len × max_num_seqs) + headroom
```

For Qwen2.5-1.5B in FP16 at 4,096 context and 32 sequences, that is roughly 8.7 GB — so the
smallest GPU tier is comfortable. A **T4-class instance (16 GB)** is the sensible choice.

> **💰 Prices change. Check the current rate on the instance selector before you deploy, and write
> down both the rate and the date.** As a rough guide, small GPU instances have historically sat
> around $0.50–$1.00 per hour, and CPU instances around $0.03–$0.10.
>
> Module 7's cost model asks you to compute dollars per million tokens. That calculation is only as
> good as the rate you put into it, so record the real one.

**4. Security level**

- **Protected** — requires your token. **Use this.** It is the right default for coursework
- **Public** — anyone with the URL can call it, and you pay for their calls
- **Private** — VPC-linked; enterprise feature, not needed here

**5. Autoscaling**

- **Minimum replicas: 0** enables scale-to-zero — the endpoint sleeps after an idle period and
  costs nothing while asleep. The next request pays a cold start
- **Minimum replicas: 1** keeps it always warm and always billing
- **Automatic scale-to-zero timeout** — commonly 15 minutes, configurable

**For the labs, set minimum 0 with a 15-minute timeout.** It is the cheapest configuration, and it
is also what module 7 asks you to measure cold starts against.

Then **Create Endpoint**. Initialization takes several minutes.

### The states, and what each one costs

You will see the endpoint move through these. **Understanding them is the difference between a
$3 course and a $300 one.**

| State | What it means | Billing |
|---|---|---|
| **Initializing** | Building and provisioning | Billing has started |
| **Running** | Serving requests | **Billing** |
| **Scaled to zero** | Auto-slept after the idle timeout | **Not billing** |
| **Paused** | You stopped it manually | **Not billing** |
| **Failed** | Something went wrong | Not billing |

Watch the transition into **Running**. The gap between "the instance exists" and "the endpoint
answers" is exactly module 6's liveness-versus-readiness distinction, visible in someone else's
control plane. Time it — module 7 asks for the number.

### Pausing — the thing to actually use

> **Pause the endpoint whenever you stop working. It is one click and it stops the billing.**

**Endpoint page → Pause** (or **Settings → Pause endpoint**).

Paused endpoints keep their entire configuration — instance type, scaling settings, custom image,
environment variables. **Resume** brings the same endpoint back in a few minutes at the same URL.

This matters because the natural rhythm of the course is to work on module 7 for an hour, stop, and
come back tomorrow. Deleting and recreating means redoing the configuration. Pausing means clicking
resume.

**Pause versus scale-to-zero versus delete:**

| | Use it when | Preserves config | Restart cost |
|---|---|---|---|
| **Scale-to-zero** | Between requests during a lab | Yes | Automatic, cold start |
| **Pause** | You are done for the session | Yes | One click, few minutes |
| **Delete** | You are done with the course | **No** | Full recreation |

**Scale-to-zero is not a substitute for pausing.** It only sleeps after the idle timeout, so an
endpoint you stop using at 17:00 still bills until 17:15. Over a course that is not much, but the
habit matters — and if you ever misconfigure the timeout, or set minimum replicas to 1 and forget,
pausing is what saves you.

### Checking your spend

**Settings → Billing** on your Hugging Face account shows current usage.

**Check it at the end of every session.** Not because it is likely to be wrong, but because the
habit of confirming that a bill stopped is the one that catches the resource you forgot.

### Deleting

When you finish the course:

**Endpoint page → Settings → Delete endpoint**, then confirm the endpoint no longer appears in your
list.

---

## Which environment for which lab

| Module | Lab | Environment |
|---|---|---|
| 1 | Where Does the Time Go? | Laptop, CPU |
| 2 | Export and Tune | Laptop, CPU |
| 3 | Serve It — **Path A** | Local Docker, CPU |
| 3 | Serve It — **Path B** | Colab, GPU |
| 4 | Shrink It and Prove It | Laptop, CPU |
| 5 | The Comparison Table | Laptop, CPU |
| 6 | Ship the Container — **Track A** | Local Docker, CPU |
| 6 | Ship the Container — **Track B** | Colab, GPU |
| 7 | Two Landlords | **Hugging Face** (+ optional RunPod) |
| 8 | Production Deployment | **Hugging Face** or Colab fallback |

---

## Total expected cost

| Environment | Cost |
|---|---|
| Laptop and local Docker | Free |
| Google Colab | Free (compute-unit allowance) |
| Hugging Face Inference Endpoints | **$3–8** |
| **Total** | **$3–8** |

That assumes you **pause endpoints when you stop working** and **delete them at the end of the
course**. An endpoint left running at minimum-replicas-1 for a month at $0.60/hour is about $430.

The gap between those two numbers is entirely habit, which is why every module from 6 onward opens
with expected spend and closes with a teardown step.

---

## Session-end checklist

Run this every time you stop working, from module 3 onward.

- [ ] Local containers stopped — `docker ps` shows nothing unexpected
- [ ] **Colab: Runtime → Disconnect and delete runtime** (closing the tab is not enough)
- [ ] **Hugging Face: endpoint Paused** — check the state reads *Paused*, not *Running*
- [ ] Results copied into your local `results.md` — Colab's filesystem is ephemeral
- [ ] At end of course only: endpoints **deleted** and billing page confirmed
