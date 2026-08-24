# LLM Inference and Deployment

**Complete course · 8 modules · 33 lessons · ~6h30m · 3 supplementary case studies**

Compiled 2026-08-21, updated 2026-08-23 (added a third case study). Student-facing materials only.

**Total cost: $3–8.** No GPU of your own required at any point — GPU work runs on free Google
Colab and a Hugging Face Inference Endpoint.

---

## Contents

- Setup Guide
- Lab Environments
- **Module 1**
  - Lesson 1.1 — Two Phases, Not One
  - Lesson 1.2 — The Memory Bill
  - Lesson 1.3 — The Four Numbers
  - Lesson 1.4 — Lab: Where Does the Time Go?
  - Module 1 Quiz
- **Module 2**
  - Lesson 2.1 — A Model Is a Graph
  - Lesson 2.2 — Execution Providers
  - Lesson 2.3 — Export and Verify
  - Lesson 2.4 — Lab: Export and Tune
  - Module 2 Quiz
- **Module 3**
  - Lesson 3.1 — The Waste in the Obvious Approach
  - Lesson 3.2 — Continuous Batching
  - Lesson 3.3 — PagedAttention
  - Lesson 3.4 — Lab: Serve It
  - Module 3 Quiz
- **Module 4**
  - Lesson 4.1 — Why Smaller Weights Run Faster
  - Lesson 4.2 — The Format Landscape
  - Lesson 4.3 — Methods and Calibration
  - Lesson 4.4 — Lab: Shrink It and Prove It
  - Module 4 Quiz
- **Module 5**
  - Lesson 5.1 — What Makes a Benchmark Trustworthy
  - Lesson 5.2 — Load and the Saturation Curve
  - Lesson 5.3 — Finding the Bottleneck
  - Lesson 5.4 — Lab: The Comparison Table
  - Module 5 Quiz
- **Module 6**
  - Lesson 6.1 — The Inference Dockerfile
  - Lesson 6.2 — Weights Are Not Code
  - Lesson 6.3 — Getting a GPU, and Proving You Have One
  - Lesson 6.4 — Lab: Ship the Container
  - Module 6 Quiz
- **Module 7**
  - Lesson 7.1 — Who Manages What
  - Lesson 7.2 — Hugging Face Inference Endpoints
  - Lesson 7.3 — Pods, Serverless, and Cold Starts
  - Lesson 7.4 — Lab: Two Landlords
  - Module 7 Quiz
- **Module 8**
  - Lesson 8.1 — One Pattern, Three Vocabularies
  - Lesson 8.2 — Choosing a Cloud
  - Lesson 8.3 — Observability for Inference
  - Lesson 8.4 — Lab: Production Deployment
  - Lesson 8.5 — The Capstone Brief
  - Module 8 Quiz
- Capstone Project
- **Case Studies (Supplementary)**
  - Deploying a GGUF Model on a Hugging Face Inference Endpoint
  - When Fine-Tuning Breaks: Catastrophic Forgetting and the Few-Shot Alternative
  - Choosing a Serving Engine: Ollama vs. vLLM vs. SGLang

---

# Setup Guide

**Complete this before module 1.** It takes 15–30 minutes, most of which is a download running in
the background. Doing it during class time means watching a progress bar instead of learning.

---

## What you need

- **Python 3.10 or newer**
- **Docker Desktop** (Windows, macOS) or **Docker Engine** (Linux) — needed from module 3
- **~20 GB of free disk** — the model, its ONNX export, quantized variants, and container images
- **8 GB of RAM minimum**, 16 GB comfortable
- Windows, macOS (Intel or Apple Silicon), or Linux
- **A Google account** — for the free Colab GPU used in modules 3, 6, and 8
- **A Hugging Face account** — free to create; you add a payment method before module 6

> **No GPU of your own is required at any point in this course.** GPU work runs on free Colab and on
> a Hugging Face Inference Endpoint. Total spend across all eight modules is **$3–8**.

`assets/lab-environments.md` covers all four environments in detail — setup, and how to stop each
one costing you anything. Read it before module 3.

---

## 1. Python and the virtual environment

Check your version:

```bash
python --version    # or python3 --version
```

If it is below 3.10, install a newer one from python.org or your package manager.

Create and activate the environment:

```bash
# macOS / Linux
python3 -m venv venv
source venv/bin/activate

# Windows PowerShell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

Your prompt should now show `(venv)`. **Activate this environment every time you work on the
course** — a missing activation is the most common cause of "the package is installed but Python
cannot find it."

---

## 2. Install the packages

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

`requirements.txt`:

```
# Core — modules 1 and 2
torch>=2.1.0
transformers>=4.44.0
accelerate>=0.30.0
sentencepiece
protobuf

# Module 2 — ONNX export and runtime
optimum[onnxruntime]>=1.20.0
onnx>=1.16.0
onnxruntime>=1.18.0

# Modules 3, 6, 7, 8 — client only.
# vLLM itself runs in a container (module 3) or on Colab (module 6),
# NOT installed locally -- its CPU build is fragile across platforms.
openai>=1.30.0
huggingface_hub>=0.23.0

# Module 5 — benchmarking and charts
matplotlib
numpy
```

> **⚠️ Version pinning**
>
> The versions above are minimums, tested as of the course's publication date. The ONNX toolchain
> (module 2) and the quantization tooling (module 4) are the two fastest-moving parts of this
> stack.
>
> If a command in a lesson fails with an error the lesson does not describe, **check your versions
> before debugging anything else.** Each affected lesson names a fallback.

### Platform notes

**Apple Silicon** — `torch` installs with Metal support automatically. Module 2's CoreML execution
provider needs `onnxruntime-silicon` rather than `onnxruntime`; lesson 2.2 explains why you should
measure it against plain CPU rather than assuming it is faster.

**Windows** — no special notes for the Python packages. Docker Desktop needs WSL 2, which its
installer sets up; allow it to when prompted.

**Linux** — no special notes.

---

## 3. Download the model

This is ~3 GB. **Start it now and read the rest of this page while it runs.**

```bash
python -c "
from huggingface_hub import snapshot_download
snapshot_download('Qwen/Qwen2.5-1.5B-Instruct')
print('Download complete.')
"
```

---

## 4. Verify

Run this. It confirms the packages work, the model loads, and — importantly — it prints the config
values that **lesson 1.2 asks you to read for yourself**.

```python
"""Setup verification for LLM Inference and Deployment."""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"

print(f"torch {torch.__version__}")

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, torch_dtype=torch.float16, device_map="cpu"
)

cfg = model.config
params = sum(p.numel() for p in model.parameters())

print("\n--- Values you need for lesson 1.2 ---")
print(f"  parameters           {params:,}  ({params / 1e9:.2f} B)")
print(f"  num_hidden_layers    {cfg.num_hidden_layers}")
print(f"  num_attention_heads  {cfg.num_attention_heads}")
print(f"  num_key_value_heads  {cfg.num_key_value_heads}")
head_dim = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
print(f"  head_dim             {head_dim}")

kv_per_token = 2 * cfg.num_hidden_layers * cfg.num_key_value_heads * head_dim * 2
print(f"\n  KV cache per token   {kv_per_token:,} bytes ({kv_per_token / 1024:.0f} KB)")
print(f"  weights (FP16)       {params * 2 / 1e9:.2f} GB")

print("\n--- Generating ---")
inputs = tokenizer("The capital of France is", return_tensors="pt")
out = model.generate(**inputs, max_new_tokens=10, do_sample=False)
print(f"  {tokenizer.decode(out[0], skip_special_tokens=True)}")

print("\nSetup complete.")
```

You should see the config values, a KV-cache-per-token figure of roughly 28 KB, a weight size of
roughly 3.08 GB, and a sensible completion.

> **If your config values differ from the lesson's**, trust yours — the model card may have
> changed. Recompute the lesson's arithmetic with your numbers. Reading values from `config.json`
> rather than accepting them from a slide is the habit lesson 1.2 is trying to build.

---

## 5. Find your memory bandwidth

Lesson 1.2 asks you to calculate a decode speed ceiling, which needs this number.

| Your hardware | Approximate bandwidth |
|---|---|
| Apple M1 | ~68 GB/s |
| Apple M1 Pro / Max | ~200 / ~400 GB/s |
| Apple M2 / M3 | ~100 GB/s |
| Apple M2 Pro / Max | ~200 / ~400 GB/s |
| DDR4-3200, dual channel | ~51 GB/s |
| DDR5-4800, dual channel | ~77 GB/s |
| DDR5-5600, dual channel | ~89 GB/s |
| **Cannot determine** | **use 50 GB/s** |

To find your memory type:

```bash
# Windows
wmic memorychip get Speed,MemoryType

# macOS
system_profiler SPHardwareDataType | grep -i memory

# Linux
sudo dmidecode -t memory | grep -i speed
```

Write the number down. You will use it in every module.

---

## 6. Find your physical core count

Module 2's thread sweep needs the **physical** core count, which is not what most tools report.

```bash
# Windows PowerShell
Get-CimInstance Win32_Processor | Select-Object NumberOfCores, NumberOfLogicalProcessors

# macOS
sysctl -n hw.physicalcpu

# Linux
lscpu -p=Core,Socket | grep -v '^#' | sort -u | wc -l
```

---

## 7. Install and configure Docker

Needed from module 3 onward. Install **Docker Desktop** (Windows, macOS) or **Docker Engine**
(Linux) from docker.com, then verify:

```bash
docker --version
docker run --rm hello-world
```

**Allocate enough memory.** Docker Desktop's default limit is too small for a 1.5B model:

> **Docker Desktop → Settings → Resources → Memory: at least 8 GB**

On Linux the container uses host memory directly, so no configuration is needed.

You do not need to pull any images now — module 3 does that.

---

## 8. Create your results file

Create `results.md` in your working directory:

```markdown
# Inference Results

**Machine:** [processor], [n] physical cores, [x] GB RAM
**Memory bandwidth:** [y] GB/s
**Model:** Qwen2.5-1.5B-Instruct
**Calculated FP16 decode ceiling:** [y GB/s ÷ 3.08 GB] tokens/sec

| Variant | Hardware | Prompt | Output | TTFT (s) | TPOT (s) | tok/s | Notes |
|---------|----------|--------|--------|----------|----------|-------|-------|
```

> **Keep this file for the whole course.** Every module adds rows, and it is a capstone
> deliverable. Reconstructing it later means redoing labs — and from module 6 onward, re-renting
> GPUs.

---

## Checklist

- [ ] Python 3.10+ installed
- [ ] Virtual environment created and activated
- [ ] Packages installed
- [ ] Model downloaded (~3 GB)
- [ ] Verification script ran and generated text
- [ ] Config values recorded
- [ ] Memory bandwidth recorded
- [ ] Physical core count recorded
- [ ] Docker installed, `hello-world` runs, memory set to 8 GB+
- [ ] Google account ready (for Colab, from module 3)
- [ ] Hugging Face account ready (payment method needed before module 6)
- [ ] `results.md` created

You are ready for module 1.


---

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


---

# Lesson 1.1 — Two Phases, Not One

**Module 1: Inference Fundamentals and Metrics** · 10 minutes · CPU

---

## Introduction

You have used a language model. You typed something, waited, and text appeared. If someone asked
you why it took as long as it did, you would probably say the model is big, or the server was
busy, and leave it there.

That answer is not good enough to optimize anything. Over the next seven modules you are going to
make this model roughly ten times faster and deploy it four different ways, and every one of those
improvements attacks a specific part of the process. So the first job is to stop seeing generation
as one thing that takes a while, and start seeing it as two very different things that happen
back to back.

Once you can tell them apart, you will be able to look at any slow deployment and say which half
is slow — which is most of the way to knowing what to do about it.

## The two phases

Generating a response has two phases with completely different performance characteristics.

**Prefill** is when the model reads your prompt. Every token in the prompt goes through the model
together, in a single pass. If your prompt is 2,000 tokens long, all 2,000 are processed at once.
This is a large amount of arithmetic happening in parallel, and computers are good at that.

The cost of prefill scales with **prompt length**.

**Decode** is when the model writes the answer. It produces one token, then uses that token to
help produce the next one, then uses both to produce the third, and so on. Each token requires a
full pass through the entire model to produce that single token.

The cost of decode scales with **output length**.

Here is the sentence worth memorizing:

> Prefill is a sprint through a lot of work at once. Decode is a long walk where you do a small
> amount of work over and over, and you cannot skip ahead.

## Why the difference exists

The asymmetry comes from one fact: **prefill knows all its inputs in advance, and decode does
not.**

When the model reads your prompt, every token is already sitting there. Nothing about token 500
depends on the model's opinion of token 499 — they were both written by you before the request
started. So the model can process all of them simultaneously.

When the model writes the answer, it cannot produce the fifth token until the fourth exists,
because the fourth token is part of the input that determines the fifth. There is nothing to
parallelize. The work has to happen in order, one step at a time.

Parallelism is available in one phase and structurally unavailable in the other. That single
fact drives almost every technique in this course.

> **⚠️ Common mistake: "long prompts are slow"**
>
> Long prompts are slow *to start*. They often barely affect what happens after the first token
> appears. A 2,000-token prompt with a 20-token answer and a 20-token prompt with a 2,000-token
> answer both move about 2,000 tokens, but they behave nothing alike — and they need opposite
> fixes.

## What this looks like in practice

Two requests, same model, same hardware:

| Shape | Prompt | Output | Where the time goes |
|---|---|---|---|
| Summarization | 2,000 tokens | 100 tokens | Prefill-dominated |
| Chat reply | 30 tokens | 500 tokens | Decode-dominated |

Now think about how each one *feels* to the person waiting.

The **summarization request** sits still. The user submits a long document and the screen shows
nothing for a while, because the model is working through 2,000 tokens of prompt. Then the summary
appears quickly, because 100 tokens of output is not much decoding.

The **chat reply** starts almost immediately — 30 tokens of prompt is nothing to prefill — and
then trickles out word by word for a while, because 500 tokens of decode takes 500 sequential
steps.

Same rough token count. Opposite experience. And critically: if you wanted to improve the first
one, you would need faster arithmetic. If you wanted to improve the second, you would need faster
memory. Those are different pieces of hardware and different techniques, and picking the wrong one
means doing a lot of work for no result.

That is why this distinction is the first thing in the course.

## Practice

For each request shape below, decide whether it is prefill-dominated or decode-dominated. Then
predict whether it would benefit more from a faster processor or from faster memory.

Write your answers down before reading the next section.

1. **RAG question-answering** — 4,000 tokens of retrieved context, 150-token answer
2. **Code autocomplete** — 500 tokens of file context, 15-token completion
3. **Story generation** — 40-token prompt, 1,500-token output
4. **Classification** — 200-token document, output is a single token: `spam` or `not spam`

### Answers

**1. RAG question-answering — prefill-dominated.** Four thousand tokens of context is a lot to
read, and 150 tokens is a short answer. Most of the wall-clock time is spent before the first
token appears. Faster arithmetic helps.

**2. Code autocomplete — prefill-dominated,** though both numbers are small. Five hundred tokens
in, fifteen out. The interesting thing here is that the whole request is short, so the user is
sensitive to *any* delay — autocomplete that takes two seconds is useless even though two seconds
is fast for a language model.

**3. Story generation — decode-dominated, heavily.** Forty tokens of prompt is nothing. Fifteen
hundred sequential decode steps is the entire cost. Faster memory helps; a faster processor
mostly will not.

**4. Classification — almost pure prefill.** Two hundred tokens in, one token out. There is
essentially no decode phase at all.

Number four is worth pausing on. A classification workload is a completely different animal from
a chat workload, even though both use "a language model." It has no meaningful decode phase, which
means most of the optimizations you will learn for chat do nothing for it — and some techniques
that are unimpressive for chat are excellent for it.

We will come back to this in module 2, when you meet an engine that happens to be very good at
exactly this shape.

> **📌 Coming up**
>
> In module 4 you will make the model four times smaller and watch decode speed up dramatically —
> while prefill barely moves. When that happens, it will not be a mystery. It will be this lesson.

## Key takeaways

- Generation has two phases: **prefill** reads the prompt in parallel, **decode** writes the
  answer one token at a time
- Prefill cost tracks **prompt length**; decode cost tracks **output length**
- Decode cannot be parallelized within a single request, because each token depends on the one
  before it
- The same total token count can produce completely different latency profiles depending on shape
- Prefill-heavy and decode-heavy workloads need different fixes — identify which you have before
  you optimize

## What's next

Decode has to see everything said so far, on every single step. If the model genuinely re-read the
entire conversation from scratch each time, decode would be far slower than it is. It does not —
it keeps the intermediate results and reuses them.

That store is what makes decode tolerable. It is also the thing that quietly consumes your memory,
and in the next lesson you will learn to price it before you rent anything.


---

# Lesson 1.2 — The Memory Bill

**Module 1: Inference Fundamentals and Metrics** · 12 minutes · CPU

---

## Introduction

"Will this model fit?" is the question that decides what hardware you rent, which is to say it
decides what you spend. Most people answer it by trying and seeing whether it crashes.

You can do better than that. Everything you need to answer it precisely is in a small text file
that ships with every model, plus arithmetic you can do on a napkin. By the end of this lesson you
will be able to look at a model, a batch size, and a context length, and say whether it fits in
16 GB — before renting anything.

You will also learn the single most useful idea in this module: why a faster processor often makes
no difference at all, and what actually sets the speed limit.

## Two things consume memory

**Weights** are the model's parameters. Fixed size, known before you start:

> **📐 Formula**
>
> `weight bytes = parameter count × bytes per parameter`

Bytes per parameter depends on the number format:

| Format | Bytes per parameter |
|---|---|
| FP32 | 4 |
| FP16 / BF16 | 2 |
| FP8 / INT8 | 1 |
| INT4 | 0.5 |

That table is a preview of module 4, where you will halve this number twice. For now, note that
weights are the *predictable* part of the memory bill.

**The KV cache** is the part that surprises people.

> During decode, the model would otherwise re-read the entire conversation from scratch for every
> new token. Instead it keeps the intermediate results for tokens it has already processed — the
> **keys** and **values** — and reuses them. That store is the **KV cache**. It trades memory for
> a very large amount of repeated work.

It is an excellent trade. It is also unbounded in a way weights are not: the cache grows with every
token generated, and it grows again with every simultaneous conversation.

> **📐 Formula**
>
> `KV bytes per token = 2 × layers × kv_heads × head_dim × bytes_per_element`
>
> The leading 2 is for keys and values. Every other term comes from the model's `config.json`.

The important property: **KV cache scales with batch size and sequence length. Weights do not.**
A model that fits comfortably serving one user can fall over serving thirty-two, and the failure
arrives suddenly rather than gradually.

## Pricing our model

Open `config.json` for Qwen2.5-1.5B-Instruct. The terms you need:

| Term | Config key | Value |
|---|---|---|
| Layers | `num_hidden_layers` | 28 |
| KV heads | `num_key_value_heads` | 2 |
| Head dimension | `head_dim` | 128 |
| Parameters | (model card) | ~1.54 B |
| Precision | FP16 | 2 bytes |

Now substitute.

**Weights:**

```
1.54e9 parameters × 2 bytes = 3.08 GB
```

**KV cache per token:**

```
2 × 28 layers × 2 kv_heads × 128 head_dim × 2 bytes = 28,672 bytes ≈ 28 KB
```

**KV cache at realistic sizes:**

```
4,096 tokens, batch 1   →  28 KB × 4,096          ≈ 112 MB
4,096 tokens, batch 32  →  28 KB × 4,096 × 32     ≈ 3.6 GB
```

Two things to notice.

**First:** at batch 1 the KV cache is a rounding error next to 3.08 GB of weights. At batch 32 it
is *larger than the weights*. If you planned memory by looking only at model size, you planned for
a workload nobody has.

**Second:** look at `num_key_value_heads`. It is 2, while this model has 12 attention heads. That
is **grouped-query attention** — several attention heads share one set of keys and values instead
of each having its own. It makes the KV cache six times smaller than it would otherwise be, and it
is a large part of why a small modern model can hold a long conversation at all.

## The speed limit nobody mentions

Here is the idea that reframes everything.

During decode, producing **one** token requires reading **every weight in the model**. All 3.08 GB
of them, from memory, to produce a single token. Then again for the next token.

So decode speed is not limited by how fast your processor can multiply. It is limited by how fast
your machine can move bytes out of memory.

> **📐 Formula**
>
> `decode ceiling (tokens/sec) ≈ memory bandwidth (bytes/sec) ÷ weight bytes`

Put your own machine's numbers in. A typical laptop with DDR5 memory has somewhere around
50 GB/s of bandwidth:

```
50e9 bytes/sec ÷ 3.08e9 bytes = ~16 tokens/sec
```

That is a ceiling. You will measure below it — the calculation assumes perfect memory utilization,
which nothing achieves. Landing somewhere between 30% and 90% of your ceiling is a normal, healthy
result.

> **⚠️ This is a bound, not a target**
>
> If you measure *above* your ceiling, your arithmetic is wrong — usually the parameter count or
> the precision. If you measure far below it, something is misconfigured. Landing comfortably
> below it is exactly what should happen.

This is what "**memory-bandwidth-bound**" means, and it explains a result that otherwise looks
absurd: adding processor cores to a decode-heavy workload often changes nothing, because the cores
were never the constraint. They were waiting for memory.

Prefill is the opposite. It is **compute-bound** — it does a great deal of arithmetic per byte it
loads, so it genuinely uses the processor and genuinely benefits from a faster one.

Different phase. Different bottleneck. Different fix. This is lesson 1.1 with numbers attached.

## Practice

### 1. The fit question

You have a **16 GB GPU**. You want to serve a **7B model in FP16** with **batch size 16** at
**8,192 tokens** of context. The model has 32 layers, 8 KV heads, and head dimension 128.

Does it fit?

<details>
<summary>Answer</summary>

**Weights:** `7e9 × 2 bytes = 14 GB`. That already consumes 14 of your 16 GB.

**KV per token:** `2 × 32 × 8 × 128 × 2 = 131,072 bytes = 128 KB`

**KV total:** `128 KB × 8,192 × 16 ≈ 16.8 GB`

You need roughly **30.8 GB** and you have 16. It does not fit — and not narrowly.

What would you change? Any of these work: quantize the weights (module 4), reduce the batch size,
reduce the maximum context length, or rent a bigger GPU. Which one you pick depends on what your
product needs, and you will make exactly this decision in module 7.
</details>

### 2. The bandwidth question

Find your own machine's memory bandwidth, or use 50 GB/s if you cannot.

Compute your predicted decode ceiling for Qwen2.5-1.5B in FP16.

**Write the number down.** The lab in lesson 1.4 measures against it.

> **Finding your memory bandwidth**
>
> - **Apple Silicon:** published per chip — M1 ~68 GB/s, M1 Pro ~200 GB/s, M2 ~100 GB/s, M3
>   ~100 GB/s. Check your specific model
> - **DDR4-3200 dual channel:** ~51 GB/s
> - **DDR5-5600 dual channel:** ~89 GB/s
> - **Cannot find it:** use 50 GB/s. The point is the comparison, not the precision

## Visual: where the memory goes

Picture a bar chart with memory on the vertical axis and batch size along the bottom — 1, 8, and
32.

Each bar has two bands. The lower band is the weights: **identical in all three bars**, because
weights do not care how many users you have. The upper band is the KV cache, and it triples, then
quadruples again, until at batch 32 it is taller than the weights beneath it.

Draw a horizontal dashed line at 16 GB. The batch-32 bar crosses it.

That picture is the whole lesson. Weights are the floor you pay to get started. The KV cache is
what determines how many people you can serve at once.

## Key takeaways

- Memory = **weights** (fixed) + **KV cache** (grows with batch size × sequence length)
- Both come from `config.json` and arithmetic — no benchmark required to predict fit
- The KV cache is negligible at batch 1 and dominant at batch 32; plan for the batch size you
  will actually run
- Grouped-query attention shrinks the KV cache substantially; check `num_key_value_heads`
- **Decode is memory-bandwidth-bound.** Its speed ceiling is `bandwidth ÷ weight bytes`
- Prefill is compute-bound. Different bottleneck, different fix

## What's next

You can now predict what your machine *should* do. Next you will learn to measure what it actually
does — in a way that survives someone checking your work.


---

# Lesson 1.3 — The Four Numbers

**Module 1: Inference Fundamentals and Metrics** · 10 minutes · CPU

---

## Introduction

Someone asks you: is the model fast?

There is no honest one-number answer. There are four numbers, they measure different things, and
two of them can move in opposite directions while the system gets better for one group of people
and worse for another.

This lesson introduces the four measurements used for the remaining seven modules. Every
optimization you make from here is an attempt to move one of them, and every claim you make about
your deployment will be phrased in them.

## The four numbers

| Metric | What it measures | Phase | What the user feels |
|---|---|---|---|
| **TTFT** — time to first token | Request sent → first token appears | Prefill | How long the screen sits blank |
| **TPOT** — time per output token | Average gap between tokens after the first | Decode | How fast the text streams |
| **Throughput** | Total tokens/sec across all concurrent requests | Both | Nothing — this is the operator's metric |
| **Latency percentiles** | p50 / p90 / p99 of end-to-end request time | Both | Whether it is reliably fast or occasionally awful |

Notice something about the first two: **TTFT and TPOT are the two phases from lesson 1.1, with a
stopwatch on each.** They are not four unrelated numbers. TTFT is prefill's score, TPOT is
decode's score, and this is exactly why the previous lesson came first.

That mapping is useful diagnostically. If TTFT is bad, look at prefill: prompt length, compute,
queueing. If TPOT is bad, look at decode: memory bandwidth, model size, contention. A single
combined "latency" number cannot tell you which, and so cannot tell you what to fix.

## Throughput serves someone else

TTFT and TPOT describe one user's experience. **Throughput** describes the machine's total output
across everyone using it.

Nobody feels throughput. But throughput is what divides into the hourly bill, so it is the number
the person paying cares about. In module 7 you will compute cost per million tokens, and
throughput sits in the denominator of that formula. Higher throughput, cheaper service.

Here is the tension you need to carry through the whole course:

> **Throughput and latency pull against each other.**
>
> You buy throughput by processing more requests together. Processing more requests together
> means each individual request shares the machine with more neighbours, so each one takes
> longer.

There is no configuration that maximizes both. Any product that claims otherwise is quoting one
of them and hoping you do not ask about the other. In module 3 you will watch these two numbers
move in opposite directions on your own machine, and in module 7 you will put a price on the
trade.

The practical consequence: **you choose a point on that curve deliberately, based on what your
product needs.** An interactive chat product picks low latency. An overnight batch job picks high
throughput. Neither choice is wrong.

## Why percentiles, not averages

Here are ten request latencies from a real service, in seconds:

```
0.9  1.0  1.0  1.1  1.1  1.2  1.2  1.3  1.4  9.0
```

Compute the summary statistics:

- **Mean:** 1.92 s
- **p50 (median):** 1.15 s
- **p90:** 1.40 s
- **p99:** ~9.0 s

Look at the mean. **1.92 seconds describes no request that actually happened.** It is nearly
double what a typical user experienced, and nearly five times faster than what the unluckiest user
experienced. It is a number that exists only in the spreadsheet.

The percentiles tell you what happened. p50 says the normal experience is about 1.15 seconds. p99
says the worst experience is about 9 seconds. Both are true, both matter, and the gap between them
is itself a finding — it says something intermittent is going wrong.

> **⚠️ Common mistake: reporting a mean latency**
>
> An average hides exactly the failures users notice. At 1,000 requests per day, a p99 of 9
> seconds is ten frustrated users every single day. That is not a rounding error; it is your
> support queue.

From here on, every latency in this course is reported as p50, p90, and p99. When you see a bare
average in a vendor benchmark, assume the tail is bad enough to hide.

## Reading a real measurement

Here is what a properly reported single request looks like:

```
prompt: 512 tokens, output: 128 tokens

TTFT         1.84 s
TPOT         0.094 s
total        13.7 s
throughput   9.3 tokens/sec   (this request, decode only)
```

Walk the arithmetic:

- **TTFT** is 1.84 s. That is prefill: reading 512 tokens.
- **Total** is 13.7 s. So decode took `13.7 − 1.84 = 11.86 s`.
- **TPOT** is decode time divided by the number of tokens *after* the first:
  `11.86 ÷ 127 = 0.094 s`.
- **Throughput** for this request is `1 ÷ 0.094 = 10.6`... except we reported 9.3, because this
  figure counts all 128 output tokens over the full 13.7 seconds. Both conventions exist. State
  which one you used.

> **⚠️ Common mistake: the TPOT off-by-one**
>
> TPOT is `decode time ÷ (output tokens − 1)`, not `÷ output tokens`. The first token is not
> produced during decode — it comes out of prefill. Dividing by 128 instead of 127 is a small
> error here and a large one on short outputs. This is the single most common mistake in this
> module.

Notice also how much the report carries besides the numbers: prompt length, output length, and
which convention was used for throughput. Without those, the numbers cannot be compared to
anything. Module 5 turns this into a rule.

## Practice

### 1. Compute percentiles by hand

Twenty request latencies, in seconds:

```
1.2  1.3  1.1  1.4  1.2  1.5  1.3  1.2  1.6  1.3
1.4  1.2  1.3  7.8  1.4  1.3  1.5  1.2  1.4  2.1
```

Sort them, then read off p50, p90, and p99. Do this manually — no library. It takes two minutes
and you will never again wonder what a percentile actually is.

<details>
<summary>Answer</summary>

Sorted:
```
1.1  1.2  1.2  1.2  1.2  1.2  1.3  1.3  1.3  1.3
1.3  1.4  1.4  1.4  1.4  1.5  1.5  1.6  2.1  7.8
```

- **p50** — the halfway point, between the 10th and 11th values: **1.3 s**
- **p90** — 90% of the way through 20 values, the 18th: **1.6 s**
- **p99** — with only 20 samples, this is effectively the maximum: **7.8 s**

Note the last point. **You cannot measure a p99 meaningfully with 20 samples.** You need hundreds
of requests before a p99 means anything. This is why module 5 insists on run counts.
</details>

### 2. The judgment question

Your service reports **p50 = 1.1 s** and **p99 = 9 s**. Your boss asks: "Is it fast?"

What do you say?

<details>
<summary>Answer</summary>

Neither number alone answers the question, and the honest response says so.

The typical user gets a 1.1-second response, which is good. One in a hundred waits nine seconds,
which is bad. Whether that is acceptable is a **product decision**, not an engineering one — it
depends on what the feature is and what users expect.

What you can add as an engineer: a p50/p99 gap that large means something intermittent is
happening — queueing, a cold cache, or a small number of unusually shaped requests. That is worth
investigating, and it is a more useful contribution than either reporting a better-sounding
average or asserting that the service is fine.
</details>

> **📌 Coming up**
>
> In module 5 you will formalize all of this into a benchmark you would be willing to defend in
> front of someone who disagrees with your conclusion. For now, the four numbers and the habit of
> reporting percentiles are enough.

## Key takeaways

- **TTFT** measures prefill; **TPOT** measures decode. Together they explain the user's experience
- **Throughput** is the operator's metric — it divides into the bill
- Throughput and latency trade against each other; pick a point on the curve deliberately
- Report **p50, p90, and p99**. An average hides the tail, and the tail is what people complain
  about
- **TPOT divides by output tokens minus one**
- You need hundreds of samples before a p99 means anything
- A number without its conditions — prompt length, output length, hardware — cannot be compared to
  anything

## What's next

Enough theory. Open a terminal, run this model on your own machine, and find out what it actually
does — including whether the bandwidth ceiling you calculated in lesson 1.2 holds up.


---

# Lesson 1.4 — Lab: Where Does the Time Go?

**Module 1: Inference Fundamentals and Metrics** · 13 minutes · CPU

---

## Introduction

Three lessons of theory. Now find out whether any of it is true on your machine.

By the end of this lab you will have proven, with your own measurements, that prompt length drives
TTFT and output length drives total time. You will have compared your measured decode speed
against the ceiling you calculated. And you will have started the results file that every
remaining module in this course adds to.

> **Before you start:** complete the setup guide — Python 3.10+, the virtual environment, and the
> Qwen2.5-1.5B-Instruct weights downloaded. If the model is not on disk yet, start that download
> now and read while it runs.

## The measurement discipline

One set of rules, used for the rest of the course:

**Warm up and discard.** The first run pays for lazy loading, cold file caches, and memory
allocation. Including it makes every later optimization look better than it is, because your
baseline absorbed the startup cost. Run once, throw the number away, then measure.

**Repeat at least three times.** One run measures one run. Report the median and look at the
spread. If your three runs vary by 20%, that variance is a finding — not something to hide by
reporting the best one.

**Record the conditions.** Model, precision, prompt length, output length, hardware. Always.

> A number without its conditions is not a measurement. It is a rumour.

## The measurement script

```python
"""Measure TTFT, TPOT, and throughput for a streamed generation."""

import time
from threading import Thread

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"

print("Loading model...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float16,
    device_map="cpu",
)
model.eval()


def measure(prompt_tokens: int, output_tokens: int) -> dict:
    """Run one generation and return its timing breakdown."""
    # Build a prompt of exactly the requested length.
    prompt = "the " * prompt_tokens
    inputs = tokenizer(prompt, return_tensors="pt")

    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True)
    kwargs = dict(
        **inputs,
        streamer=streamer,
        max_new_tokens=output_tokens,
        min_new_tokens=output_tokens,   # force a fixed output length
        do_sample=False,                # greedy: repeatable across runs
    )

    start = time.perf_counter()
    thread = Thread(target=model.generate, kwargs=kwargs)
    thread.start()

    ttft = None
    count = 0
    for _ in streamer:
        if ttft is None:
            ttft = time.perf_counter() - start   # first token ends prefill
        count += 1
    thread.join()

    total = time.perf_counter() - start
    decode_time = total - ttft

    # TPOT divides by tokens AFTER the first. The first token came from
    # prefill, not decode. Dividing by `count` here is the classic error.
    tpot = decode_time / max(count - 1, 1)

    return {
        "ttft": ttft,
        "tpot": tpot,
        "total": total,
        "tokens": count,
        "tok_per_sec": count / total,
    }


def run(prompt_tokens: int, output_tokens: int, repeats: int = 3) -> None:
    print(f"\nprompt={prompt_tokens} output={output_tokens}")

    measure(prompt_tokens, output_tokens)   # warmup, discarded
    print("  (warmup discarded)")

    results = [measure(prompt_tokens, output_tokens) for _ in range(repeats)]

    for i, r in enumerate(results, 1):
        print(f"  run {i}: TTFT {r['ttft']:.2f}s  "
              f"TPOT {r['tpot']:.4f}s  {r['tok_per_sec']:.1f} tok/s")

    rates = sorted(r["tok_per_sec"] for r in results)
    ttfts = sorted(r["ttft"] for r in results)
    print(f"  median: TTFT {ttfts[len(ttfts) // 2]:.2f}s  "
          f"{rates[len(rates) // 2]:.1f} tok/s")


if __name__ == "__main__":
    run(prompt_tokens=128, output_tokens=128)
```

Read it before running it. You extend this script in module 2, generalize it in module 5, and
point it at cloud endpoints in module 8 — it is worth understanding now rather than treating as a
black box you will later need to modify.

Three things to note:

- **`do_sample=False`** makes generation greedy and therefore repeatable. You are measuring speed,
  not creativity, and random sampling would add noise to every comparison
- **`min_new_tokens`** forces the exact output length you asked for, so your workload shape is
  what you think it is
- **The TPOT line** divides by `count - 1`. Read the comment

## Exercise 1 — Baseline

Run the script as written: 128-token prompt, 128-token output.

Record TTFT, TPOT, and tokens/sec.

This is the number every optimization for the next seven modules is measured against. Make it
honest — close other applications, plug the laptop in, and do not run it while something else is
compiling.

## Exercise 2 — Grow the prompt

Hold the output at 128 tokens. Run with prompt lengths of **128**, **512**, and **2,048**.

Chart TTFT and TPOT against prompt length.

**Expected finding:** TTFT rises roughly in proportion to prompt length. TPOT barely moves.

Write one sentence explaining why, then check it against lesson 1.1.

> **Slow machine?** The 2,048-token run may take a few minutes on CPU. Start it, then read
> exercise 3 while it works.

## Exercise 3 — Grow the output

Hold the prompt at 128 tokens. Run with output lengths of **32**, **128**, and **512**.

**Expected finding:** TTFT is flat across all three. Total time rises roughly linearly with output
length.

One sentence again.

Exercises 2 and 3 together are the empirical proof of lesson 1.1: one knob moves TTFT and leaves
the rest alone, the other moves total time and leaves TTFT alone. Two phases, independently
controllable.

> **If your numbers disagree with the expected shape**, that is a real finding worth chasing. The
> usual causes, in order of likelihood: you forgot the warmup; something else is using the CPU;
> the laptop is thermally throttling after several minutes of load; or you are swapping to disk
> because memory is tight. Check those before concluding the theory is wrong.

## Exercise 4 — Check your arithmetic

Two calculations against your own measurements.

**a) KV cache.** Using the lesson 1.2 formula, compute the KV cache size for your longest run
(2,048-token prompt + 128 output = 2,176 tokens, batch 1).

```
KV bytes per token = 2 × 28 × 2 × 128 × 2 = 28,672 bytes
2,176 tokens × 28,672 bytes ≈ 62 MB
```

Small, at batch 1 — exactly as lesson 1.2 predicted.

**b) The bandwidth ceiling.** Take the ceiling you calculated in lesson 1.2's practice. Compare it
against your measured tokens/sec from exercise 1.

```
ratio = measured tokens/sec ÷ calculated ceiling
```

Record the ratio.

> **How to read your ratio**
>
> - **0.3 to 0.9** — normal and healthy. You are memory-bandwidth-bound, as expected, and losing
>   the rest to imperfect memory utilization. Nothing is wrong
> - **Above 1.0** — your arithmetic is wrong, not your machine. Recheck the parameter count and
>   the precision. You cannot exceed a bandwidth ceiling
> - **Below 0.2** — something is misconfigured. Check for background load, thermal throttling,
>   or swapping
>
> **Below the ceiling is not failure.** The ceiling is a bound. Being at 60% of it means the
> theory works.

## Deliverable — start your results file

Create a file called `results.md` and keep it for the entire course.

```markdown
# Inference Results

**Machine:** [your CPU], [n] physical cores, [x] GB RAM, [y] GB/s memory bandwidth
**Model:** Qwen2.5-1.5B-Instruct
**Calculated FP16 decode ceiling:** [n] tokens/sec

| Variant | Hardware | Prompt | Output | TTFT (s) | TPOT (s) | tok/s | Notes |
|---------|----------|--------|--------|----------|----------|-------|-------|
| PyTorch FP16 | CPU | 128 | 128 | | | | module 1 baseline |
| PyTorch FP16 | CPU | 512 | 128 | | | | |
| PyTorch FP16 | CPU | 2048 | 128 | | | | |
| PyTorch FP16 | CPU | 128 | 512 | | | | |
```

> **⚠️ This file is a capstone deliverable**
>
> Every module from here adds rows. In module 8 you will assemble all of them into one comparison
> table and argue from it. Reconstructing missing measurements at that point means redoing labs —
> and, from module 6 onward, re-renting GPUs. Keep the file.

## Key takeaways

- **Warm up, repeat, record conditions** — every measurement, for the rest of this course
- Prompt length drives TTFT; output length drives total time. You proved both on your own hardware
- Your measured tokens/sec should sit below your calculated ceiling and within striking distance
  of it
- Above the ceiling means bad arithmetic; far below means a misconfiguration
- `results.md` is the reference point for all seven remaining modules

## What's next

You now know exactly how slow this model is on your laptop — and, more usefully, why. It is
memory-bandwidth-bound, and you have the number to prove it.

The first fix is not a bigger machine. It is getting the model out of the research framework that
trained it and into a runtime built to execute it. That is module 2, and it is the only thing that
changes.


---

# Module 1 Quiz — Inference Fundamentals and Metrics

**8 questions · ~20 minutes · Open notes**

You may use `config.json`, your `results.md`, and a calculator. You may not use a running model —
every question here is answerable with arithmetic and reasoning.

---

## Question 1 — Multiple choice

A request has a 3,000-token prompt and a 40-token output. Which change would most improve its
end-to-end latency?

- **A.** Quantizing the model from FP16 to INT4
- **B.** Upgrading to a machine with faster memory bandwidth
- **C.** Upgrading to a machine with a faster processor
- **D.** Increasing the batch size

---

## Question 2 — Short answer

A colleague reports: *"Our chat service got slower this week. Average latency went from 1.2 to 1.4
seconds."*

State two things wrong with this report, and name the specific measurements you would ask for.

---

## Question 3 — Calculation

A model has these properties:

```
parameters          13 B
precision           FP16
num_hidden_layers   40
num_key_value_heads 8
head_dim            128
```

You want to serve it at **8,192 tokens** of context with **batch size 8**.

**a)** Compute the weight memory.
**b)** Compute the KV cache memory.
**c)** Would this fit on a 48 GB GPU? Show your reasoning.
**d)** If not, name two changes that would make it fit, and state what each one costs you.

---

## Question 4 — Multiple choice

A student measures 22 tokens/sec on a model whose calculated bandwidth ceiling is 18 tokens/sec.

What is the most likely explanation?

- **A.** The machine has unusually efficient memory access
- **B.** There is an error in the ceiling calculation
- **C.** The measurement included the warmup run
- **D.** Grouped-query attention is reducing the bytes that need to be read

---

## Question 5 — Calculation and interpretation

Twelve request latencies, in seconds:

```
2.1  2.3  2.2  2.4  2.2  2.5  2.3  2.2  2.6  2.3  2.4  14.8
```

**a)** Compute the mean and the p50.
**b)** Explain, in one sentence, why reporting the mean here would mislead a reader.
**c)** You have 12 samples. What can you honestly say about p99? Explain.

---

## Question 6 — Practical

You measure a streamed request and record:

```
prompt        400 tokens
output        200 tokens
TTFT          1.6 s
total time    12.0 s
```

**a)** Compute TPOT.
**b)** Compute throughput for this request, stating which convention you used.
**c)** The same model on the same machine, with a 1,600-token prompt and a 200-token output,
       produces a total time of 15.1 s. Estimate its TTFT and explain your reasoning.

---

## Question 7 — Short answer

Two services run the same model on the same hardware.

- **Service A:** classification. 500-token documents in, one token out.
- **Service B:** chat. 40-token prompts in, 600 tokens out.

Both are too slow. You have budget to upgrade **one** component on **one** machine.

Which component for which service, and why? Answer for both services.

---

## Question 8 — Practical

Your teammate sends you this benchmark result and asks whether the optimization is worth shipping:

```
Before:  8.2 tokens/sec
After:   9.1 tokens/sec
```

Write the three questions you would ask before answering.

---
---

# Answer Key

## Question 1 — **C. A faster processor**

3,000 tokens in and 40 out is heavily **prefill-dominated**. Prefill is compute-bound, so faster
arithmetic is what helps.

- **A** is wrong because quantization primarily addresses memory bandwidth, which limits decode.
  With only 40 output tokens there is barely any decode to improve
- **B** is wrong for the same reason — bandwidth limits decode
- **D** improves aggregate throughput across many requests, not the latency of this one

*Tests: LO1 — identifying the dominant phase and matching a fix to it.*

## Question 2

**Two problems:**

1. **It reports a mean.** An average hides the tail. The p99 could have gone from 3 s to 30 s while
   the mean moved 0.2 s, and the p99 is what users complain about
2. **It gives a single combined latency.** That conflates prefill and decode. TTFT rising and TPOT
   rising indicate different problems with different fixes

**What to ask for:** TTFT and TPOT separately, each at p50/p90/p99, plus the workload shape (prompt
and output lengths) for both weeks — because if users started sending longer prompts, nothing is
wrong with the service at all.

*Tests: LO3 — reporting discipline, applied to a realistic report.*

## Question 3

**a) Weights**
```
13e9 × 2 bytes = 26 GB
```

**b) KV cache**
```
per token: 2 × 40 × 8 × 128 × 2 = 163,840 bytes = 160 KB
total:     160 KB × 8,192 × 8 ≈ 10.5 GB
```

**c) Does it fit on 48 GB?**
```
26 + 10.5 = 36.5 GB, plus ~2-3 GB of activations and overhead ≈ 39 GB
```
**Yes** — it fits, with roughly 9 GB of headroom. Tight but workable.

Full marks require noting the headroom for activations. A student who answers "36.5 < 48, yes" has
the right conclusion via incomplete reasoning.

**d)** If it did *not* fit, two changes:

- **Quantize to INT8** — weights drop to 13 GB, saving 13 GB. Cost: some quality degradation, which
  must be measured
- **Reduce batch size to 4** — KV cache halves to 5.25 GB. Cost: half the concurrent capacity
- **Reduce max context to 4,096** — KV cache halves. Cost: shorter conversations

*Tests: LO2 — the arithmetic that decides hardware, with the trade-offs named.*

## Question 4 — **B. There is an error in the ceiling calculation**

**You cannot exceed a bandwidth ceiling.** It is a physical bound: you cannot read the weights
faster than the memory can supply them.

Measuring above it means the calculation is wrong — most likely the parameter count, the precision,
or the memory bandwidth figure.

- **A** is wrong: efficiency can bring you *closer* to the ceiling, never past it
- **C** would make the measurement look *worse*, not better
- **D** is a distractor. GQA reduces KV cache bytes, not weight bytes, and the ceiling is about
  weights

*Tests: LO2 and LO3 — understanding that a bound is a bound. Deliberately impossible.*

## Question 5

**a)**
```
mean = 40.3 ÷ 12 = 3.36 s
sorted: 2.1 2.2 2.2 2.2 2.3 2.3 2.3 2.4 2.4 2.5 2.6 14.8
p50 = midpoint of 6th and 7th = 2.3 s
```

**b)** The mean of 3.36 s describes no request that occurred — it is 46% above the typical
experience and 77% below the worst. One outlier dragged it away from both realities.

**c)** **Essentially nothing.** With 12 samples, p99 is the maximum, and a maximum from 12 samples
tells you almost nothing about the true 99th percentile. You would need several hundred requests
before a p99 is meaningful.

Full marks require part **c** — recognizing that a percentile needs sufficient samples is the point
of the question.

*Tests: LO3 — percentile computation plus the limits of small samples.*

## Question 6

**a)**
```
decode time = 12.0 − 1.6 = 10.4 s
TPOT = 10.4 ÷ (200 − 1) = 10.4 ÷ 199 = 0.0523 s
```
Dividing by 200 gives 0.052 — nearly identical here, but mark down if the reasoning shows `÷ 200`,
because on a 5-token output the same error is 25%.

**b)**
```
200 tokens ÷ 12.0 s = 16.7 tokens/sec  (all output tokens over total time)
```
Or `1 ÷ 0.0523 = 19.1 tokens/sec` (decode rate only). **Either is acceptable if stated.** Full marks
require naming the convention.

**c)** The prompt is 4× longer, so **TTFT should be roughly 4× higher: about 6.4 s**.

Check: `15.1 − 6.4 = 8.7 s` of decode for 199 tokens = 0.0437 s TPOT — close to the original
0.0523, which is consistent with TPOT being largely independent of prompt length.

Full marks require the reasoning, not just the number.

*Tests: LO1 and LO3 — the TPOT off-by-one and the prefill/decode independence.*

## Question 7

**Service A (classification, prefill-dominated): upgrade the processor.**
500 tokens in and one out is almost pure prefill, which is compute-bound. Faster arithmetic
directly reduces TTFT, which here is essentially the whole request.

**Service B (chat, decode-dominated): upgrade memory bandwidth.**
40 tokens in and 600 out means 600 sequential decode steps, each reading all the weights. Faster
memory raises the ceiling. A faster processor would mostly wait.

The point: **same model, same hardware, opposite upgrades.** The workload decides.

*Tests: LO1 — applying the phase distinction to a purchasing decision.*

## Question 8

Any three of:

1. **What was the workload shape?** Prompt length, output length, concurrency. An 11% gain on one
   shape may be zero on another
2. **How many runs, and what was the variance?** If run-to-run spread is ±10%, this difference is
   indistinguishable from noise
3. **Was there a warmup, and was it applied to both?** Measuring a warm "after" against a cold
   "before" manufactures improvements
4. **What is the bandwidth ceiling?** If 8.2 was already at 90% of ceiling, 9.1 is near the physical
   limit and there is nothing left to gain
5. **What did it cost?** Complexity, load time, or maintenance burden

*Tests: LO3 — the reporting standard, applied critically to someone else's claim.*


---

# Lesson 2.1 — A Model Is a Graph

**Module 2: ONNX Runtime** · 10 minutes · CPU

---

## Introduction

In module 1 you ran a model and measured how slow it was. You probably assumed the slowness was
the model's fault — it has 1.5 billion parameters, and reading 3 GB of them per token is genuinely
a lot of work.

Some of it was. Some of it was PyTorch.

When you called `model.generate()`, Python read your model's `forward()` method line by line and
dispatched each operation as it encountered it. Every layer. Every token. Every time. That
interpretation is enormously convenient while you are changing the model daily, and it is pure
overhead once the model is frozen and running a million times.

This lesson is about the idea that fixes it — and it is an idea that carries well beyond ONNX. By
the end of the module you will have a measurably faster model on the same hardware.

## Two things with confusingly similar names

Get this distinction straight now, because the naming trips up almost everyone.

**ONNX is a file format.** It describes a computation graph: here are the operations, here is how
data flows between them, here are the constant weights. It says nothing about who runs it, or on
what hardware, or how fast.

**ONNX Runtime is an engine.** It loads a graph in that format and executes it, quickly. It is one
of several things that can.

A useful analogy: ONNX is to ONNX Runtime roughly as HTML is to a browser. The format is a
description; the runtime is a program that does something with it. You could write another engine
that reads the same format, and people have.

## Why a graph is faster than a script

Three reasons, and they compound.

**The whole computation is known in advance.** An exported graph can be inspected end to end
before a single number is multiplied. PyTorch in eager mode sees one operation at a time, executes
it, and only then looks at the next. You cannot optimize across operations you have not seen yet.

**That enables rewriting.** Once the engine has the whole graph, it can change it:

- **Operator fusion** — adjacent operations become one. Instead of computing a matrix multiply,
  writing the result to memory, reading it back, and adding a bias, a fused operation does both
  without the round trip
- **Constant folding** — anything computable at load time is computed once, at load time, and
  replaced with its result
- **Buffer reuse** — memory for intermediate results is planned ahead and recycled instead of
  allocated and freed repeatedly

**Python leaves the loop.** Execution happens in compiled code with no interpreter between
operations.

Now connect this to module 1. Decode is **memory-bandwidth-bound** — the constraint is bytes moved,
not arithmetic performed. Every fused operation is one fewer round trip to memory. That is why
graph optimization helps decode specifically, and it is the same lever module 4 will pull much
harder by making the weights themselves smaller.

> **⚠️ Common mistake: thinking ONNX compresses the model**
>
> It does not. An exported graph computes the same mathematics on the same weights and produces
> the same outputs. Any difference beyond floating-point noise is a **bug**, not a trade-off. This
> is precisely why lesson 2.3 verifies output parity before celebrating any speedup.

## A concrete rewrite

Take a fragment of a network:

```
    input
      │
   MatMul  ←── weights
      │
     Add    ←── bias
      │
     Relu
      │
    output
```

Three operations. Executed naively, each one reads its input from memory, computes, and writes
its output back — six memory transactions for three operations.

The optimizer fuses them:

```
    input
      │
 FusedMatMulAddRelu  ←── weights, bias
      │
    output
```

One operation. Two memory transactions. Identical output.

That is a toy example. The one that matters for a transformer is larger: the attention block and
its surrounding normalization collapse into a small number of fused kernels, removing dozens of
separate memory round trips **per layer**. With 28 layers, executed once per generated token, the
savings accumulate quickly.

## When a graph is the wrong choice

Exported graphs are not universally better. They are better for a specific situation: **the model
is frozen and running many times.**

| Situation | Favours |
|---|---|
| Model architecture changes every few days | Eager PyTorch |
| Model is frozen and serving production traffic | Exported graph |
| You need a breakpoint inside `forward()` | Eager PyTorch |
| Deploying where there is no Python | Exported graph |
| Control flow depends on tensor values at runtime | Eager PyTorch |
| Same model must run on a laptop, a phone, and a server | Exported graph |

The fifth row deserves a note, because it is the one that bites. Tracing — the mechanism used to
produce the graph — records what happened for one specific input. If your model contains an
`if` statement whose branch depends on the values flowing through it, the trace records **only
the branch that was taken**. The exported graph will confidently take that branch forever.

For mainstream transformer architectures this is rarely a problem, because they do not branch on
data. It is worth knowing about, because when it does happen the resulting model is wrong rather
than broken, and wrong is harder to notice.

## Practice

Sort each characteristic into "favours eager PyTorch" or "favours an exported graph," and give
yourself one sentence of reasoning for each:

1. You are trying three attention variants this week
2. Your model has shipped and serves 10,000 requests per day
3. Your deployment target is an ARM device with no Python runtime
4. You need to inspect intermediate activations while debugging a quality issue
5. You want the same artifact to run on CPU in development and GPU in production
6. Your model selects a code path based on an input classifier's output

<details>
<summary>Answers</summary>

1. **Eager.** Export is a build step, and a build step you run daily for a model you are still
   designing is friction with no payoff
2. **Graph.** Frozen and high-volume is exactly the case export exists for
3. **Graph.** This is not even a performance argument — it is the only option
4. **Eager.** Graph execution gives you an output, not a debugger
5. **Graph.** One artifact, several execution backends. This is lesson 2.2's subject
6. **Eager**, or restructure the model. Data-dependent control flow is the tracing failure mode.
   The export will "succeed" and silently hard-code one branch
</details>

> **📌 Coming up**
>
> Module 3 introduces a completely different engine — one built specifically for serving many
> concurrent users on GPUs. It is not a competitor to what you are learning here; it is a
> different tool for a different workload, and you will be able to say which is which.

## Key takeaways

- **ONNX** is a portable description of a computation graph; **ONNX Runtime** is one engine that
  executes such graphs
- Knowing the whole graph in advance enables **operator fusion**, **constant folding**, and
  **buffer reuse**
- Fewer memory round trips is exactly what a memory-bandwidth-bound workload needs
- An exported graph computes identical mathematics — verify parity, always
- Frozen models favour graphs; changing models and data-dependent control flow favour eager
  execution

## What's next

A graph says *what* to compute and never *on what*. So when ONNX Runtime loads your graph on an
Intel laptop, an M-series Mac, or an NVIDIA server, something has to decide how each operation
actually runs.

That something is a plugin — and choosing the right one, then verifying it did what you expected,
is most of the performance available in this module.


---

# Lesson 2.2 — Execution Providers

**Module 2: ONNX Runtime** · 10 minutes · CPU

---

## Introduction

You have a graph. It describes operations and how data flows between them, and it is deliberately
silent about hardware.

Something has to bridge that gap. In ONNX Runtime, that something is called an execution provider,
and this lesson is about choosing one — and about the check most people skip, which is why their
"GPU deployment" sometimes runs slower than the CPU version.

## What an execution provider is

> An **execution provider** is a pluggable backend that knows how to run graph operations on one
> particular kind of hardware.

ONNX Runtime ships with several:

| Provider | Hardware |
|---|---|
| **CPU** | Any processor. Always available, always the fallback |
| **CUDA** | NVIDIA GPUs |
| **TensorRT** | NVIDIA GPUs, with aggressive ahead-of-time optimization |
| **DirectML** | Any DirectX 12 GPU on Windows — including AMD and Intel integrated |
| **CoreML** | Apple Silicon |
| **OpenVINO** | Intel CPUs, integrated GPUs, and accelerators |

You supply an **ordered preference list**. The runtime walks your graph and assigns each operation
to the first provider in your list that can handle it. Anything nobody claims falls back to CPU,
which is why CPU is always in the list whether you put it there or not.

```python
session = ort.InferenceSession(
    "model.onnx",
    providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
)
```

That reads as: use CUDA where possible, CPU for the rest.

## The part that catches people

Providers do not all support every operation. So the runtime **partitions** the graph — it splits
it into subgraphs, each assigned to one provider.

Every boundary between two providers is a device transfer. Tensors get copied from GPU memory to
system memory, or back.

Here is the consequence, and it is not intuitive:

> A graph that lands 95% on the GPU and 5% on the CPU can be **slower** than the same graph
> running entirely on the CPU.

Because that 5% is not a contiguous block at the end. It is scattered through the middle. Each
unsupported operation splits its neighbourhood into three pieces — GPU work, a transfer to CPU,
the CPU operation, a transfer back, more GPU work. Twenty scattered unsupported operations means
forty device transfers per forward pass, and on a small model those transfers can cost more than
all the compute you moved to the GPU.

**So the practical rule is: check how your graph was actually partitioned. Do not assume that
naming a fast provider made anything fast.**

Turn up the runtime's logging and it will tell you:

```python
options = ort.SessionOptions()
options.log_severity_level = 1   # verbose: reports node placement

session = ort.InferenceSession("model.onnx", options, providers=[...])
```

The output reports how many nodes went to each provider and which operations fell back. If you see
your graph fragmented across many small subgraphs, you have found your problem.

> **⚠️ Common mistake: assuming the GPU is being used**
>
> "I set the CUDA provider" is not evidence. The runtime silently falls back for anything CUDA
> cannot handle, and a heavily partitioned graph produces correct results at disappointing speed.
> This same trap reappears in module 6 in a nastier form, when a container runs on CPU without
> telling you.

## Choosing a provider

| Your hardware | Start with | Note |
|---|---|---|
| NVIDIA GPU | CUDA | Try TensorRT if the extra build time pays back |
| Windows, any GPU | DirectML | Works with AMD and Intel integrated graphics |
| Apple Silicon | CoreML, then CPU | Transformer operator coverage is uneven — **measure both** |
| Intel CPU | CPU, or OpenVINO | OpenVINO sometimes wins on Intel hardware |
| No GPU | CPU | Genuinely competitive for a 1.5B model — this is our lab |

The Apple Silicon row is not hedging. CoreML's coverage of transformer operations has historically
been patchy, and a partitioned CoreML graph can lose to a clean CPU run. Measure both and use
whichever wins on your machine. This is a case where the general advice is genuinely "it depends,"
and the honest response is to test.

The last row is worth stating plainly: for a 1.5B model serving one request at a time, CPU with
ONNX Runtime is a legitimate production choice, not a compromise for people without GPUs. Module
2's lab runs entirely there.

## Reading a partition log

A healthy partition for our model looks roughly like:

```
[CUDAExecutionProvider] assigned 1,847 nodes
[CPUExecutionProvider]  assigned 12 nodes
Number of subgraphs: 3
```

Three subgraphs, twelve CPU nodes clustered at the edges. Fine.

An unhealthy one:

```
[CUDAExecutionProvider] assigned 1,610 nodes
[CPUExecutionProvider]  assigned 249 nodes
Number of subgraphs: 87
```

Eighty-seven subgraphs means 86 boundaries, each costing device transfers, executed once per
token. This graph will underperform, and the fix is to find which operator is unsupported and
either update the runtime, raise the opset version at export, or replace the operation.

## Practice

### 1. Pick a provider order

For each machine, write your provider list and one sentence of justification:

1. A Windows laptop with Intel integrated graphics
2. A Linux server with an NVIDIA A100
3. An M2 MacBook Air
4. A cloud VM with 16 vCPUs and no GPU

<details>
<summary>Answers</summary>

1. `["DmlExecutionProvider", "CPUExecutionProvider"]` — DirectML reaches integrated graphics that
   CUDA cannot. Whether it beats CPU for a small model is worth measuring
2. `["CUDAExecutionProvider", "CPUExecutionProvider"]`, or TensorRT if you can absorb the longer
   build. Note that at this scale of hardware you would more likely reach for module 3's engine
3. `["CoreMLExecutionProvider", "CPUExecutionProvider"]` **and** `["CPUExecutionProvider"]`, then
   compare. Do not assume the accelerator wins
4. `["CPUExecutionProvider"]` — and this is a perfectly respectable deployment for a 1.5B model
</details>

### 2. Diagnose a slowdown

You set the CUDA provider first and measured a **20% slowdown** versus CPU-only. Name two
plausible causes.

<details>
<summary>Answer</summary>

**Heavy partitioning.** Unsupported operators scattered through the graph produce many subgraph
boundaries, and the device transfers cost more than the compute you gained. Check the partition
log first — this is the most common cause.

**The model is too small to amortize launch overhead.** Every GPU operation carries a fixed cost
to dispatch. At batch size 1 on a 1.5B model, the actual compute per operation is small enough
that the overhead can dominate. GPUs win when there is enough work per launch to hide it — which
is what batching, in module 3, is for.

Both are real, both are common at this model scale, and the partition log distinguishes them.
</details>

> **📌 Coming up**
>
> The "too small to amortize" answer is the seed of module 3. GPUs are not fast at doing one small
> thing; they are fast at doing many things at once. Making that happen is what a purpose-built
> serving engine does.

## Key takeaways

- Execution providers are hardware backends; you give an **ordered preference list**
- Unsupported operators cause **partitioning**, and every partition boundary costs device
  transfers
- A mostly-GPU graph can be slower than an all-CPU graph — check the partition, do not assume
- Enable verbose logging to see node placement and subgraph count
- CPU is a legitimate, competitive choice for small models
- On Apple Silicon, measure CoreML against CPU rather than assuming the accelerator wins

## What's next

You know what a graph is and who runs it. Now produce one — and meet the two things that reliably
break during export, plus the verification step that catches the failures which do not announce
themselves.


---

# Lesson 2.3 — Export and Verify

**Module 2: ONNX Runtime** · 12 minutes · CPU

---

## Introduction

Time to produce a graph.

Export is usually a single command, and when it works it feels trivial. This lesson spends most of
its time on the two ways it breaks and on the step people skip when it appears to succeed —
because a successful export and a *correct* export are different things, and the difference is
invisible until production.

> **⚠️ Version warning**
>
> This is the most version-sensitive lesson in the course. The versions this lesson was tested
> against are listed in the setup guide. If export fails with an error not described here, check
> your versions before debugging anything else — and use the pre-exported fallback model rather
> than losing the lab to a toolchain problem.

## How export works, and why that matters

Export works by **tracing**. The exporter runs a sample input through the model, records every
operation that executes, and writes the sequence out as a graph.

That mechanism explains both failure modes. The exporter only knows what it saw happen, for the
one input it was given.

### Failure mode 1: shapes get frozen

The tracer saw an input of a specific size — say 128 tokens. Unless you tell it otherwise, the
graph it writes expects exactly that size forever. Send it 512 tokens and it rejects them.

The fix is to declare which dimensions are allowed to vary — the **dynamic axes**. For a language
model, two must be dynamic:

- **batch** — you will want to process more than one sequence at a time
- **sequence length** — prompts vary, and the KV cache grows every step

Getting this wrong produces a model that works perfectly in your test and fails on the second real
request. It is the most common export bug and the reason for exercise 4 below.

### Failure mode 2: unsupported operators

ONNX defines a fixed set of operators, versioned by **opset**. A model using something outside
that set cannot be exported.

Remedies, in escalating order of effort:

1. **Raise the opset version.** Newer opsets cover more operations
2. **Update the exporter.** Support arrives continuously
3. **Replace the operation** in the model with an equivalent that is supported

For mainstream transformer architectures this is now rare — the common building blocks are all
covered. It is worth knowing about because when it does happen, the error message is inscrutable
and you will want to recognize the category immediately.

## Exporting the model

Optimum wraps the export and handles the transformer-specific details:

```bash
optimum-cli export onnx \
    --model Qwen/Qwen2.5-1.5B-Instruct \
    --task text-generation-with-past \
    qwen-onnx/
```

Two flags matter:

- **`--task text-generation-with-past`** — the `with-past` part tells the exporter to include the
  KV cache in the graph's inputs and outputs. Without it you get a graph that recomputes the whole
  sequence every token, which is correct and catastrophically slow. This is module 1's KV cache,
  now as a graph signature
- **The output directory** receives several files, not one

> This export takes several minutes on a laptop and produces no output while it works. It has not
> hung. Start it now, and read the rest of this lesson while it runs.

### What you get

```
qwen-onnx/
├── model.onnx              the graph structure — small
├── model.onnx_data         the weights — ~3 GB
├── config.json             model configuration
├── tokenizer.json          tokenizer
└── ...
```

The weights live in a separate file because the graph format has a 2 GB size limit that model
weights blow straight through. The graph references the external data file; both must travel
together. This matters in module 6, when you decide where weights live in a container.

## Verifying the export

**A successful export is not a correct export.** The export can complete, produce valid files,
load without error, and generate fluent text — while computing something subtly different from the
original model.

So verify. Run the same input through both models and compare the numbers.

```python
"""Verify that the exported ONNX graph matches the original model."""

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from optimum.onnxruntime import ORTModelForCausalLM

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
ONNX_DIR = "qwen-onnx/"
TOLERANCE = 1e-3

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
torch_model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float32)
onnx_model = ORTModelForCausalLM.from_pretrained(ONNX_DIR)


def compare(text: str) -> None:
    inputs = tokenizer(text, return_tensors="pt")

    with torch.no_grad():
        torch_logits = torch_model(**inputs).logits.numpy()
    onnx_logits = onnx_model(**inputs).logits.numpy()

    max_diff = np.max(np.abs(torch_logits - onnx_logits))
    passed = max_diff < TOLERANCE

    print(f"  tokens: {inputs['input_ids'].shape[1]}")
    print(f"  max absolute difference: {max_diff:.2e}")
    print(f"  {'PASS' if passed else 'FAIL'} (tolerance {TOLERANCE:.0e})")


print("Short input:")
compare("The capital of France is")

print("\nLong input (a length never seen during export):")
compare("The quick brown fox jumps over the lazy dog. " * 60)
```

### Reading the result

> **📐 The tolerance rule**
>
> - **Differences up to about `1e-3`** — ordinary floating-point divergence. Fusion reorders
>   arithmetic, and floating point is not associative. Expected and fine
> - **Differences much larger than that** — something is actually wrong. Most often a shape that
>   should be dynamic and is not, or an unintended precision change during export

A passing run looks like:

```
Short input:
  tokens: 6
  max absolute difference: 3.81e-05
  PASS (tolerance 1e-03)
```

A failure looks like a difference of `0.4`, or an outright shape error on the long input. Either
way, do not proceed — a graph that computes something else is worse than no graph.

## Practice

Work through these in order. This is the fragile step, so go carefully.

### 1. Export

Run the export command above. Note the wall-clock time it takes.

### 2. Inventory the output

List the files in `qwen-onnx/` and identify each one. What is the total size on disk? How does it
compare to the original model's 3.08 GB from module 1?

<details>
<summary>What to expect</summary>

Roughly the same total size, because the weights are the same weights in the same precision. ONNX
does not compress. If your export is dramatically smaller, check whether it exported in a
different precision than you intended.
</details>

### 3. Verify at 128 tokens

Run the parity check on the short input. Record the max absolute difference.

### 4. Verify at 512 tokens

Run it on the long input — **a length the exporter never saw**.

> This is the exercise that proves your dynamic axes are right. If step 1 was done wrong, this is
> where it surfaces, and that is exactly what it is for. A model that passes at the export length
> and fails at any other length has frozen shapes.

Record the result. If it fails, re-export with dynamic axes declared and try again.

## Key takeaways

- Export works by **tracing**, which is why it captures shapes and can miss operations
- Declare **batch and sequence dimensions dynamic**, or the graph accepts only one input size
- Use `--task text-generation-with-past` so the KV cache is part of the graph
- Weights live in a separate file because of a 2 GB format limit; they must travel together
- **Always verify parity**, at a stated tolerance, at a length you did not export with
- Differences up to ~`1e-3` are floating-point noise; much larger means a real bug

## What's next

The graph is exported and proven correct. It is also not yet tuned.

ONNX Runtime has a handful of session settings that change throughput substantially, and the right
values depend on the machine in front of you rather than on anything you can look up. In the lab
you will find yours, measure the improvement against your module 1 baseline, and decide when this
engine is the right tool at all.


---

# Lesson 2.4 — Lab: Export and Tune

**Module 2: ONNX Runtime** · 13 minutes · CPU

---

## Introduction

You have a verified graph. Now make it fast on *your* machine, measure how much you gained, and
learn where this engine belongs in the toolbox.

## Three knobs

**Graph optimization level.** How aggressively the runtime rewrites the graph when it loads.
Higher levels fuse more operations and take longer to load. Level 3 ("all") is the usual answer.
The cost is startup time — which is free for a server that starts once, and expensive for
something that cold-starts on every request. Hold that thought; module 7 attaches a dollar figure
to it.

**Thread counts.** Two separate settings:

- **`intra_op_num_threads`** — how many threads split a *single* operation across cores
- **`inter_op_num_threads`** — how many *independent* operations run concurrently

More is not monotonically better. Past a point, thread coordination and memory contention cost
more than the added parallelism returns. And transformer graphs are largely sequential — each
layer feeds the next — so `inter_op` rarely helps them. Your tuning effort belongs on `intra_op`.

**I/O binding.** Pre-allocating input and output buffers so the runtime stops copying data in and
out on every call. Minor on CPU, significant on GPU where the copies cross a device boundary.

## Configuring a session

```python
import onnxruntime as ort
from optimum.onnxruntime import ORTModelForCausalLM

options = ort.SessionOptions()

# Fuse aggressively. Slower to load, faster to run.
options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

# Split single operations across this many threads.
# Start at your PHYSICAL core count, then sweep — see exercise 2.
options.intra_op_num_threads = 8

# Transformer graphs are sequential; extra inter-op threads rarely help.
options.inter_op_num_threads = 1

model = ORTModelForCausalLM.from_pretrained(
    "qwen-onnx/",
    session_options=options,
    provider="CPUExecutionProvider",
)
```

Keep this snippet. You reuse it in module 6, inside a container.

> **Finding your physical core count** (not the logical count most tools report):
>
> - **Windows:** `Get-CimInstance Win32_Processor | Select NumberOfCores`
> - **macOS:** `sysctl -n hw.physicalcpu`
> - **Linux:** `lscpu -p=Core,Socket | grep -v '^#' | sort -u | wc -l`

## Exercise 1 — The headline number

Run your **module 1 benchmark script, unchanged**, against the ONNX model. Same prompt length,
same output length, same warmup discipline, same number of repeats.

Record TTFT, TPOT, and tokens/sec beside your PyTorch baseline in `results.md`.

> **What to expect**
>
> On CPU, expect a meaningful improvement — commonly somewhere in the range of **1.3× to 2× on
> decode**, occasionally more.
>
> That range is wide on purpose. The actual figure depends on your processor, your memory, your
> thread configuration, and how well the fusions map to your hardware. **Your job in this exercise
> is to measure your gain, not to confirm a specific number.** If you got 1.4×, you did not do it
> wrong.

Why is the gain not larger? Because module 1 already told you the answer: decode is
memory-bandwidth-bound. ONNX Runtime removes interpreter overhead and reduces memory round trips,
which helps — but it does not change the fact that 3.08 GB of weights must cross the memory bus
for every token. That is module 4's job.

## Exercise 2 — Thread sweep

Fix everything else. Run with `intra_op_num_threads` at **1, 2, 4, and your physical core count**.

Chart tokens/sec against thread count.

**Expected shape:** throughput rises, then flattens, and often *declines* past the physical core
count.

Write one sentence explaining the shape. Then answer specifically: **did your peak land at the
physical core count or the logical (hyperthreaded) count?**

<details>
<summary>What you should find</summary>

Peak throughput is usually at or near the **physical** core count. Hyperthreading gives two
logical cores that share one physical core's execution resources — useful when threads stall
waiting on memory in unpredictable patterns, less useful for dense numerical work where both
threads want the same units at the same time.

Past the peak, adding threads adds coordination overhead and memory contention without adding
capability, so throughput falls.
</details>

## Exercise 3 — Optimization level

Run at **level 0** (`ORT_DISABLE_ALL`) and **level 3** (`ORT_ENABLE_ALL`).

Record two things for each: **model load time** and **tokens/sec**.

**Expected:** level 3 loads more slowly and runs faster.

Now the judgment question. Which level would you choose for:

- **A server that starts once and runs for a week?**
- **A serverless function that cold-starts on every request?**

<details>
<summary>Discussion</summary>

For the long-running server, level 3, obviously. You pay the load cost once and collect the
speedup for a week.

For the serverless function it is genuinely arguable. If the extra load time is a few seconds and
the function handles one short request per invocation, you may spend more on optimization than you
recover. If it handles a long-running batch, level 3 still wins.

There is no universal answer, and that is the point. Module 7 measures cold starts on a real
scale-to-zero deployment and turns this into an arithmetic problem rather than a judgment call.
</details>

## Exercise 4 — Best configuration

Combine the winners from exercises 2 and 3. Re-measure. Record the final tuned ONNX row in
`results.md`.

Your results file should now look something like:

```markdown
| Variant | Hardware | Prompt | Output | TTFT (s) | TPOT (s) | tok/s | Notes |
|---------|----------|--------|--------|----------|----------|-------|-------|
| PyTorch FP16 | CPU | 128 | 128 | 1.84 | 0.094 | 10.6 | module 1 baseline |
| ONNX FP16 (default) | CPU | 128 | 128 | | | | opt level 3, 1 thread |
| ONNX FP16 (tuned) | CPU | 128 | 128 | | | | opt level 3, N threads |
```

## When to use ONNX Runtime — and when not to

You have made this engine fast. Now learn where it belongs, because the next module introduces a
different one and you should not think of them as competitors.

### Reach for ONNX Runtime when

- **You are serving on CPU.** This is its strongest case, and it is a real production choice
- **You are on non-NVIDIA hardware** — Apple Silicon, AMD, Intel integrated graphics
- **You are deploying to edge, mobile, or embedded targets.** Often the only option
- **Your model is small.** Less overhead to amortize
- **Your workload is prefill-heavy** — classification, embedding, reranking. Remember module 1's
  exercise: a classification workload has almost no decode phase, and it suits this engine well
- **You need one artifact that runs in several places.** Export once, run on many backends

### Reach for something else when

- **You are serving a large model on NVIDIA GPUs at high concurrency**
- **You need continuous batching** across many simultaneous users
- **You want PagedAttention-style KV cache management**

Those three are module 3's subject exactly.

> **The honest framing**
>
> The same 1.5B model, on CPU, serving one user at a time, is well served by ONNX Runtime. The
> same model on a GPU serving fifty concurrent users will be beaten badly by vLLM.
>
> Neither engine is better. The workloads are different, and matching the engine to the workload
> is the skill.

## Key takeaways

- ONNX Runtime beat your PyTorch baseline on your own hardware — and you have both numbers
- Thread count peaks near the **physical** core count and degrades past it
- Higher optimization levels trade load time for run speed; which wins depends on deployment shape
- The gain is bounded by memory bandwidth — module 4 attacks that directly
- ONNX Runtime suits CPU, edge, non-NVIDIA, and prefill-heavy workloads
- GPU serving at concurrency belongs to a different engine

## What's next

Every measurement in this course so far assumed **one request at a time**.

Real servers receive fifty at once, and the obvious way to handle that wastes most of an expensive
GPU. Module 3 is about what a purpose-built LLM server does instead — and you will watch throughput
and latency move in opposite directions on your own machine.


---

# Module 2 Quiz — ONNX Runtime

**7 questions · ~20 minutes · Open notes**

---

## Question 1 — Multiple choice

You export a model to ONNX. It works perfectly with your 128-token test prompt. In production it
fails on the second request.

What is the most likely cause?

- **A.** The opset version is too low
- **B.** Batch and sequence dimensions were not declared as dynamic axes
- **C.** The execution provider is not supported on the production machine
- **D.** The external weights file was not deployed alongside the graph

---

## Question 2 — Practical

Here is a partition log from a "GPU deployment" that is running 15% slower than the CPU version:

```
[CUDAExecutionProvider] assigned 1,610 nodes
[CPUExecutionProvider]  assigned   249 nodes
Number of subgraphs: 87
```

**a)** Explain the slowdown.
**b)** Name two things you would try.

---

## Question 3 — Short answer

Your parity check reports:

```
max absolute difference: 0.41   (tolerance 1e-3)
```

**a)** Should you ship this model? Answer yes or no.
**b)** Justify your answer, and name the two most likely causes.

---

## Question 4 — Scenario

For each deployment, choose an execution provider order and give one sentence of justification.

**a)** A desktop application distributed to customers running mixed Windows hardware — some with
NVIDIA GPUs, some with AMD, some with integrated graphics only.

**b)** An internal batch service running on a 32-vCPU cloud VM with no GPU, processing documents
overnight.

**c)** An iOS app doing on-device text classification.

---

## Question 5 — Multiple choice

Which workload is the **best** fit for ONNX Runtime rather than a GPU serving engine like vLLM?

- **A.** A chat product serving 200 concurrent users on an A100
- **B.** A document classification service running on CPU-only cloud instances
- **C.** A code-generation assistant producing long outputs for 50 concurrent developers
- **D.** A high-throughput summarization pipeline on a multi-GPU server

---

## Question 6 — Practical

Your team lead proposes: *"Let's raise the graph optimization level to 3 everywhere. It's strictly
better — more fusion means faster inference."*

**a)** What is the missing consideration?
**b)** Name one deployment where level 3 is clearly right and one where it is arguable.

---

## Question 7 — Short answer

You run a thread sweep on a machine with 8 physical cores and 16 logical cores. Results:

| `intra_op` threads | tokens/sec |
|---|---|
| 1 | 6.2 |
| 2 | 11.1 |
| 4 | 17.8 |
| 8 | 21.3 |
| 16 | 19.1 |

**a)** Which setting would you ship?
**b)** Explain the shape of this curve — specifically why 16 is worse than 8.

---
---

# Answer Key

## Question 1 — **B. Dynamic axes were not declared**

Export works by **tracing** — it records what happened for one specific input. Without declaring
which dimensions may vary, the graph is frozen at the traced size. It works at 128 tokens and
rejects anything else.

- **A** would cause a failure at *export* time, not at inference
- **C** would fail consistently, including on the first request
- **D** would prevent the model from loading at all

*Tests: LO1 — the export failure mode that appears in production rather than in testing.*

## Question 2

**a)** **Eighty-seven subgraphs means 86 partition boundaries.** Each boundary is a device transfer
— tensors copied between GPU and system memory. That happens on every forward pass, which for
decode means every token. The transfer overhead exceeds the compute gained by moving work to the
GPU.

The 249 CPU nodes are not clustered at the edges; they are scattered through the graph, fragmenting
it.

**b)** Any two of:

- **Identify which operators fell back to CPU** and why. Raise the opset version at export, or
  update the runtime — support arrives continuously
- **Replace the unsupported operation** during export with a supported equivalent
- **Run entirely on CPU.** A clean single-provider graph can beat a fragmented multi-provider one,
  and this is a legitimate answer rather than a defeat
- **Reconsider whether this model and batch size suit a GPU at all** — at small scale, launch
  overhead may dominate regardless

*Tests: LO2 — reading a partition log and acting on it.*

## Question 3

**a) No.**

**b)** The tolerance for ordinary floating-point divergence from reordered operations is around
`1e-3`. A difference of `0.41` is **more than 400× that** — this is not numerical noise, it is a
different computation.

The two most likely causes:

1. **A shape declared static that should be dynamic**, so the graph is computing over the wrong
   extent
2. **An unintended precision change during export** — for example the graph exported in a different
   dtype than the reference model

A model that computes something else is worse than having no exported model at all, because it
produces plausible output. Fix the export and re-verify.

*Tests: LO1 — the verification standard, and the discipline to act on a failed check.*

## Question 4

**a) `["DmlExecutionProvider", "CPUExecutionProvider"]`** — DirectML works across NVIDIA, AMD, and
Intel integrated graphics on Windows, so one build covers the whole customer base. CUDA would only
serve a subset and would require shipping a second configuration.

**b) `["CPUExecutionProvider"]`** — no GPU is available. Note this is a **good** fit: the workload
is document processing (prefill-heavy) on CPU with plenty of cores, which is ONNX Runtime's
strongest case rather than a compromise.

**c) `["CoreMLExecutionProvider", "CPUExecutionProvider"]`, and measure both.** CoreML is the
platform-native accelerator, but transformer operator coverage is uneven — a heavily partitioned
CoreML graph can lose to a clean CPU run. Full marks require the "measure both" clause.

*Tests: LO2 — provider selection driven by the deployment situation.*

## Question 5 — **B. Document classification on CPU-only instances**

This is ONNX Runtime's best case on two counts: **CPU serving**, and a **prefill-heavy workload**
(long documents in, a label out) with essentially no decode phase.

- **A, C, D** all describe GPU serving at concurrency, which is what continuous batching and
  PagedAttention exist for. vLLM would substantially outperform ONNX Runtime on all three

*Tests: LO4 — matching engine to workload, both directions.*

## Question 6

**a) The missing consideration is load time.** Higher optimization levels do more graph rewriting at
load, so the model takes longer to become ready. Level 3 trades startup time for run speed.

**b)**

- **Clearly right:** a long-running server that starts once and serves for days or weeks. The load
  cost is paid once and the speedup collects indefinitely
- **Arguable:** a scale-to-zero serverless function that cold-starts frequently. If it handles one
  short request per invocation, the extra seconds of load may exceed the time saved during
  execution. Module 7 measures this exact trade with money attached

Full marks require recognizing that "strictly better" is the flawed part of the claim.

*Tests: LO3 — understanding a setting as a trade rather than a dial to maximize.*

## Question 7

**a) Ship 8** — the physical core count, which produced peak throughput of 21.3 tok/s.

**b)** Three regions:

- **1 → 8:** throughput rises with added parallelism, though with diminishing returns (1→2 nearly
  doubles; 4→8 gains only 20%). Each additional thread contributes real work, but coordination
  overhead grows
- **At 8:** peak, matching the **physical** core count
- **8 → 16:** throughput *declines*. Sixteen logical cores are eight physical cores with
  hyperthreading, so the extra eight threads share execution resources with the first eight rather
  than adding capability. You get thread coordination overhead and memory contention with no
  additional compute

Full marks require the physical-versus-logical distinction as the explanation for the decline.

*Tests: LO3 — interpreting a tuning sweep rather than just reading off the maximum.*


---

# Lesson 3.1 — The Waste in the Obvious Approach

**Module 3: vLLM and Continuous Batching** · 12 minutes · CPU

---

## Introduction

Every measurement you have taken so far assumed one request at a time. That is a reasonable way to
learn, and it is not how servers work.

Fifty requests arrive at once and you have one GPU. What do you do?

This lesson works through the two obvious answers and shows you exactly how much of an expensive
machine each one wastes. The next lesson shows what a purpose-built server does instead. The
arithmetic here is the reason that fix exists, so do it properly.

## Option one: one at a time

Handle each request fully, then start the next. Correct, simple, and it wastes almost the entire
machine.

Module 1 told you why. Decode is memory-bandwidth-bound: producing one token requires reading
every weight in the model. All 3.08 GB, per token.

Now here is the thing that makes batching work. Reading those same 3.08 GB of weights to produce
**fifty tokens for fifty different requests** costs barely more than reading them for one. The
weights are the expensive part, and they get read once either way.

Serially, you pay the weight-reading cost fifty times and get fifty tokens. In a batch, you pay it
once and get fifty tokens.

That is not a small optimization. It is close to a fifty-fold difference in the dominant cost, and
it is why nobody serves LLMs one request at a time.

## Option two: static batching

Group the requests, run them together, return the results. This is what any reasonable engineer
tries next, and it is a large improvement over serial.

It also has a flaw that stays invisible until you look at the shape of real traffic.

**Requests in a batch finish at different times.**

Batch eight chat requests. One user asks a yes/no question and gets a 20-token answer. Another
asks for an explanation and gets 500 tokens. The batch runs until the **longest** member finishes.

So the request that completed at token 20 sits in its slot for another 480 steps. It computes
padding. It holds memory. It produces nothing. And its user — who asked the shortest question —
has been waiting the entire time.

> **The key consequence**
>
> With static batching, your effective batch size **decays over the life of the batch**. You start
> with eight useful slots and end with one, and you paid for eight the whole way.

## Doing the arithmetic

Eight requests with these output lengths:

```
20   35   50   80   120   200   350   500
```

**Useful work:**

```
20 + 35 + 50 + 80 + 120 + 200 + 350 + 500 = 1,355 tokens
```

**What you paid for:** the batch runs until the longest request finishes, which is 500 steps. All
eight slots are occupied for all 500 steps.

```
8 slots × 500 steps = 4,000 slot-steps
```

**Utilization:**

```
1,355 ÷ 4,000 = 33.9%
```

Two-thirds of the machine's time computed nothing.

### The picture

Draw a timeline. Eight rows, one per request, time running left to right.

Each row is shaded solid while its request is actually generating, and hatched once it has
finished but is still occupying its slot. Row one — the 20-token request — is a tiny solid sliver
followed by an enormous hatched bar. Row eight is solid all the way across.

The result is a staircase of waste, with one long bar at the bottom holding everything else
hostage.

And note what the picture shows about latency: **the 20-token request took as long as the
500-token one**, from its user's point of view. The fastest question got the slowest answer.

## Practice

Compute utilization for two more workloads. Same eight slots, same method.

### Workload 1 — uniform

Eight requests, all exactly **100 tokens**.

<details>
<summary>Answer</summary>

Useful: `8 × 100 = 800` tokens.
Paid: the longest is 100, so `8 slots × 100 steps = 800` slot-steps.
Utilization: **100%.**

Static batching is *perfect* here. Nothing is wasted, because nothing finishes early.
</details>

### Workload 2 — skewed

Eight requests: **seven at 30 tokens, one at 600**.

<details>
<summary>Answer</summary>

Useful: `(7 × 30) + 600 = 810` tokens.
Paid: `8 × 600 = 4,800` slot-steps.
Utilization: **16.9%.**

Worse than the first example. Seven requests finish in the first 5% of the batch's life and then
idle for the remaining 95%.
</details>

### The generalizing question

**What property of a workload determines how badly static batching wastes?**

<details>
<summary>Answer</summary>

The **variance** in output length — not the average.

Workload 1 had an average of 100 tokens and wasted nothing. Workload 2 had an average of about 101
tokens and wasted 83% of the machine. Same average, completely different outcome.

This matters because it tells you which workloads have a problem:

- **Chat** has enormous output-length variance. Some answers are a word, some are three
  paragraphs. Worst case
- **Classification** produces one token every time. Zero variance, batches perfectly — which is
  another reason, alongside module 2's, that classification workloads suit different tooling
- **Summarization** with a length constraint sits somewhere in between
</details>

> **📌 Coming up**
>
> Keep the 33.9% figure. Lesson 3.2 runs the same workload under a scheduler that fixes this, and
> the comparison is the point of the module.

## Key takeaways

- Serving requests serially wastes memory bandwidth: the weights are re-read for every request
- Batching amortizes the weight read across every request in the batch — this is why it works
- **Static batching runs until its longest member finishes**
- Finished requests hold their slots, computing padding and blocking their own completion
- Waste scales with **output-length variance**, not average length
- Our example workload achieved **33.9% utilization** — the machine idled two-thirds of the time
- The shortest request experienced the longest wait

## What's next

The waste has an obvious shape: a slot becomes free and nothing takes it.

So let something take it.


---

# Lesson 3.2 — Continuous Batching

**Module 3: vLLM and Continuous Batching** · 12 minutes · CPU

---

## Introduction

Lesson 3.1 ended with 33.9% utilization and an obvious diagnosis: slots free up and nothing takes
them.

The fix is exactly what you would guess, and this lesson is mostly about being precise regarding
what it does and does not buy you — because the naive version of the answer is wrong in an
instructive way.

## The idea

> **Continuous batching**: the moment a request finishes, a waiting request takes its slot — on
> the very next step. The batch is never drained and refilled. It is continuously topped up.

You will also see it called **in-flight batching** or **iteration-level scheduling**. The last name
is the most informative, because it says what actually changed:

**The scheduler makes a decision every iteration, not once per batch.**

Before each forward pass, the scheduler asks three questions:

1. Did anything finish?
2. Is there room in the running set?
3. Is there memory for another sequence's KV cache?

If the answers allow it, waiting requests join immediately. Every step, the batch is as full as
memory permits.

## Running the numbers

Take the exact workload from lesson 3.1 and simulate it. Here is the scheduler, in ten lines —
check it yourself rather than trusting the result:

```python
def simulate(lengths, capacity):
    """Return (wall-clock steps, slot-steps consumed)."""
    queue = list(lengths)
    running = []
    steps = slot_steps = 0

    while queue or running:
        while queue and len(running) < capacity:   # top up
            running.append(queue.pop(0))
        slot_steps += len(running)                 # only occupied slots work
        running = [r - 1 for r in running]         # everyone produces a token
        running = [r for r in running if r > 0]    # finished ones leave
        steps += 1

    return steps, slot_steps
```

### Case A: eight requests, eight slots

```
lengths  = [20, 35, 50, 80, 120, 200, 350, 500]
capacity = 8
useful   = 1,355 tokens

static:      500 steps,  4,000 slot-steps,  33.9% utilization
continuous:  500 steps,  1,355 slot-steps,  100% utilization
```

Look carefully at that result, because it contains the lesson's most important subtlety.

**Utilization went from 34% to 100%. Wall-clock time did not change at all.** Both take 500 steps.

Why? Because there were exactly eight requests and eight slots. **Nothing was waiting.** Continuous
batching freed up capacity — but there was no queue to fill it from, so the freed capacity sat
idle instead of computing padding. The 500-token request still takes 500 steps either way.

> **⚠️ Common mistake: expecting continuous batching to speed up an existing batch**
>
> It does not make any individual request faster. It makes **freed capacity available to other
> requests**. If there are no other requests, there is nothing to gain in wall-clock terms.

### Case B: twenty-four requests, eight slots

Now give it a queue. Same eight length values, three times over:

```
useful = 4,065 tokens

static:      1,500 steps,  12,000 slot-steps,  33.9% utilization
continuous:    780 steps,   4,065 slot-steps,  100% utilization

wall-clock speedup: 1.92x
```

There it is. With a queue to draw from, the recovered capacity does real work, and the same
workload completes in roughly half the time on the same hardware.

Static batching had to run three separate batches, each waiting for its own 500-token straggler:
`3 × 500 = 1,500` steps. Continuous batching kept all eight slots busy until the work ran out,
finishing in 780 — the extra 780 − 508 steps being the tail, where the queue has emptied and the
last long requests run with fewer than eight slots occupied.

### Case C: the uniform workload

Twenty-four requests, all exactly 100 tokens:

```
static:      300 steps,  100% utilization
continuous:  300 steps,  100% utilization

speedup: 1.00x
```

**No improvement whatsoever.** There was no variance-driven waste, so there was nothing to
recover.

This is the result to remember. Continuous batching does not make batching better in general. It
recovers **one specific kind of waste** — the waste caused by requests in a batch finishing at
different times. Where that waste does not exist, the technique does nothing.

## The picture

Redraw lesson 3.1's timeline with the same eight rows.

In the static version, each row was solid while working and hatched while idling in place. In the
continuous version, **the hatched regions are gone** — the instant a row's request finishes, a new
request occupies that row and the shading continues unbroken.

Two diagrams, identical layout, one with holes and one without. That pairing is the whole concept.

## What it costs

Continuous batching is not free, and the honest accounting matters.

**Throughput rises substantially.** Demonstrated above.

**Per-request latency usually rises slightly.** More requests share the machine's memory
bandwidth, so each individual one advances a little more slowly.

**Tail latency improves considerably.** Requests stop waiting for *unrelated* requests to finish.
In the static case, a 20-token question submitted just after a 500-token batch started had to wait
for that entire batch. Now it does not.

So: median latency may get slightly worse, p99 latency gets much better, and throughput goes up.
This is module 1, lesson 1.3's throughput-versus-latency tension, arriving with real numbers.

## Why this needs the next lesson

Admitting a request mid-flight means finding it KV cache memory **right now**, in whatever amount
it needs, without disturbing the sequences already running.

Traditional allocation cannot do that. If you preallocate fixed-size cache slots, you must reserve
space for the maximum possible sequence length in every slot — which means very few slots, which
defeats the entire purpose.

Continuous batching is only practical if memory can be allocated in small pieces, on demand. That
is what lesson 3.3 is about, and it is why these two ideas always appear together.

## Practice

### 1. Predict before you calculate

Would continuous batching help a workload of 16 requests, all exactly 200 tokens, with 8 slots?

<details>
<summary>Answer</summary>

**Barely — a 1.00× speedup.**

Static: two batches of 8, each running 200 steps = 400 steps, 100% utilization.
Continuous: 8 slots busy for 400 steps = 400 steps, 100% utilization.

Zero variance means zero recoverable waste. If you predicted a large gain, you have found a real
gap worth closing: continuous batching recovers variance waste specifically, and nothing else.
</details>

### 2. Calculate

A queue of 20 requests with output lengths `[50, 400, 60, 55, 380, 45, 70, 420, 50, 65, 400, 55,
48, 390, 62, 58, 410, 52, 44, 395]` and a running set capped at 4.

Estimate the step count under both schemes.

<details>
<summary>Answer</summary>

Static: five batches of 4. Each batch's length is its longest member. Grouping in order, the
batch maxima are 400, 380, 420, 400, and 410 → **2,010 steps**.

Continuous: total useful tokens = 3,509. With 4 slots always full, the floor is
`3,509 ÷ 4 ≈ 878` steps, plus a tail where the queue empties — call it **roughly 900–950 steps**.

About a **2.2× improvement**, driven by the fact that this workload alternates short and long
requests, which is high variance.
</details>

### 3. Reason about latency

Continuous batching improved your throughput by 1.92×. Did every user's request get faster?

<details>
<summary>Answer</summary>

**No.**

Users who would have waited for an unrelated batch to drain before their request even started are
dramatically better off — their queueing time collapsed.

A user whose request was already running in the first batch may be slightly *worse* off, because
they now share bandwidth with a fuller set of neighbours for longer.

Throughput and per-request latency are different quantities that can move in different directions.
A 1.92× throughput gain is not a 1.92× latency improvement for anybody.
</details>

## Key takeaways

- Continuous batching schedules **per iteration**, not per batch
- Freed slots refill immediately, so the batch stays full
- It recovers waste caused by **output-length variance** — and only that waste
- With no queue, it raises utilization but not wall-clock speed
- With a queue, our example workload completed **1.92× faster** on the same hardware
- On a uniform workload it does **nothing** — 1.00×
- Throughput rises; tail latency falls; median latency may rise slightly
- It requires on-demand KV cache allocation, which is the next lesson

## What's next

Slotting a new request into a running batch means finding it cache memory instantly. Reserving
maximum-length space per slot makes that impossible.

The fix borrows an idea from operating systems, and it is the reason modern LLM serving is
affordable at all.


---

# Lesson 3.3 — PagedAttention

**Module 3: vLLM and Continuous Batching** · 12 minutes · CPU

---

## Introduction

Continuous batching requires admitting a request into a running batch instantly, which requires
finding it KV cache memory instantly.

This lesson is about why that was hard, how much memory the obvious approach wastes, and the
operating-systems idea that fixed it. It is the single largest efficiency gain in modern LLM
serving, and the arithmetic is simple enough to do in your head.

## The problem

Module 1 gave you the formula: the KV cache grows by a fixed amount per token. For our model,
about 28 KB per token.

A server does not know how long a response will be. The user asks a question; the answer might be
five tokens or five hundred. So the naive approach is to reserve enough for the worst case, per
request slot.

Do the damage arithmetic:

> **📐 The cost of reservation**
>
> ```
> max_model_len                   = 4,096 tokens
> KV per token (Qwen2.5-1.5B)     ≈ 28 KB
>
> reserved per slot               = 4,096 × 28 KB  ≈ 112 MB
> typical actual use (300 tokens) =   300 × 28 KB  ≈ 8.4 MB
>
> waste per slot                  ≈ 93%
> ```

Ninety-three percent.

Put it in terms that matter operationally. Suppose you have enough free memory for 100 slots'
worth of reserved cache. You can serve **100 conversations** — but they are using, on average,
about 7% of what you set aside for them. The memory to serve 1,400 conversations is sitting there,
allocated, untouched, because it was promised to sequences that will never grow long enough to use
it.

That is the constraint that made LLM serving expensive before this was solved. And it interacts
badly with continuous batching: fewer slots means less scope for the scheduler to keep the batch
full.

## The operating-system idea

Operating systems solved this problem decades ago for program memory.

A program does not receive one contiguous block sized for its maximum possible appetite. It
receives fixed-size **pages**, which need not be next to each other in physical memory. A page
table maps the program's tidy sequential view onto pages scattered anywhere. Nothing is reserved
for what the program *might* use — pages arrive when needed.

Apply that to the KV cache:

> **PagedAttention** stores the KV cache in fixed-size **blocks**, each holding a small number of
> tokens. Each sequence has a **block table** mapping its logical token positions onto physical
> blocks located anywhere in memory. A new block is allocated only when the current one fills.

## What this buys

**Reservation disappears.** A 300-token conversation occupies about 300 tokens' worth of blocks.
Not 4,096.

**Internal waste is bounded and small.** The only waste is the partly-filled last block of each
sequence — at most one block's worth, regardless of how short the sequence is or how long the
maximum is. With a block size of 16 tokens, that is at most 15 tokens of waste per sequence, or
about 420 KB. Compare to 104 MB under reservation.

**External fragmentation disappears.** All blocks are the same size, so any free block fits any
sequence. There is no situation where you have enough total free memory but cannot use it because
it is in the wrong-sized pieces.

**Blocks can be shared.** This one deserves its own section.

## Prefix sharing

Two requests that begin with the same tokens produce the same keys and values for those tokens.
Identical content, identical computation, identical result.

So they can point at the **same physical blocks**, and diverge only when their content diverges —
at which point the block being written gets copied first, so neither corrupts the other. This is
copy-on-write, the same mechanism operating systems use when a process forks.

Why this matters in practice:

- **A shared system prompt.** Every request in your application starts with the same 500-token
  instruction block. Under sharing, that is stored **once** for all concurrent requests, not once
  per request
- **Few-shot examples.** Same argument, often much longer
- **Multiple samples from one prompt.** Generating five candidate answers to the same question
  shares the entire prompt

Serving many requests that share a long prefix is therefore far cheaper than a naive memory
calculation suggests. This is a real production lever, and it is worth designing for — putting the
shared instructions at the *front* of the prompt so the common prefix is as long as possible.

> **Beyond this course.** vLLM's prefix sharing is opportunistic — it reuses a matching prefix
> when one happens to be in memory. Some engines (SGLang, notably) build their entire scheduler
> around this idea instead, using a prefix-sharing cache called RadixAttention to actively route
> requests toward cached prefixes rather than reuse them by chance. That is most valuable for
> traffic this course's lab does not generate — AI agents and multi-turn chat, where most of each
> new request repeats the previous one. See `assets/case-study-serving-engine-landscape.md` if you
> want to see where vLLM sits next to that engine, and Ollama, on a wider map.

> **A note on scope**
>
> This lesson does not cover how the attention computation reads keys and values scattered across
> non-contiguous blocks. That is a kernel implementation detail. What you need is the memory
> model, and you now have it.

## A worked layout

Block size: 16 tokens. Three sequences of 35, 8, and 100 tokens.

```
sequence A   35 tokens  →  3 blocks  (48 token capacity, 13 wasted)
sequence B    8 tokens  →  1 block   (16 token capacity,  8 wasted)
sequence C  100 tokens  →  7 blocks  (112 token capacity, 12 wasted)

total: 11 blocks = 176 tokens of capacity
       for 143 tokens of content
       → 81% efficient
```

Now the same three sequences under reservation at `max_model_len = 4,096`:

```
3 slots × 4,096 tokens = 12,288 tokens reserved
       for 143 tokens of content
       → 1.2% efficient
```

**81% versus 1.2%.** Those two numbers sitting side by side are the lesson.

### With sharing

Suppose sequences A and B both begin with the same 200-token system prompt.

Under paging without sharing, that prefix costs 13 blocks each — 26 blocks total. Under sharing,
both block tables point at the **same 13 blocks**, and each sequence allocates its own blocks only
where the content differs. Thirteen blocks saved out of 26 for the shared portion, and the saving
grows linearly with the number of concurrent requests using that prompt.

## Practice

### 1. Block arithmetic

Block size 16. How many blocks does each sequence need, and how many tokens are wasted?

- 10 tokens
- 47 tokens
- 130 tokens

<details>
<summary>Answers</summary>

- **10 tokens** → 1 block (capacity 16), **6 wasted**
- **47 tokens** → 3 blocks (capacity 48), **1 wasted**
- **130 tokens** → 9 blocks (capacity 144), **14 wasted**

Total waste across all three: 21 tokens ≈ 588 KB. Under reservation at 4,096, the same three
sequences would have reserved 12,288 tokens ≈ 336 MB.
</details>

### 2. Capacity planning

A GPU has **8 GB free** after loading weights. KV cache is **28 KB per token**. Average
conversation length is **400 tokens**.

- a) How many total tokens of cache fit?
- b) How many concurrent conversations is that, under paging?
- c) How many under 4,096-token reservation?

<details>
<summary>Answers</summary>

**a)** `8 GB ÷ 28 KB ≈ 285,000 tokens`

**b)** `285,000 ÷ 400 ≈ 713 concurrent conversations`

**c)** Each slot reserves `4,096 × 28 KB ≈ 112 MB`, so `8 GB ÷ 112 MB ≈ 71 slots`

**713 versus 71.** A tenfold difference in how many users one GPU serves, from a memory management
decision — no change to the model, the hardware, or the arithmetic being performed.

This is why the technique matters, and it connects directly back to lesson 3.2: ten times the
concurrent capacity is ten times the scope for the scheduler to keep the batch full.
</details>

### 3. Judgment: why not block size 1?

If smaller blocks mean less waste, would a block size of **1 token** be ideal? Waste would be
zero.

<details>
<summary>Answer</summary>

No — and this is a good instinct that runs into real costs.

Smaller blocks mean **more blocks**, which means larger block tables to store and more indirection
to follow on every attention step. The bookkeeping overhead grows as the waste shrinks, and past a
point you spend more on managing memory than you save by managing it precisely.

Real implementations use 16 or 32 tokens per block as a balance. The waste at that size is already
small enough — at most 15 or 31 tokens per sequence — that further reduction is not worth the
overhead.
</details>

## Key takeaways

- Reserving maximum-length KV cache per slot wastes roughly **93%** of it
- **PagedAttention** stores cache in fixed-size blocks with per-sequence block tables, allocated on
  demand
- Waste falls to at most one partial block per sequence
- All blocks are the same size, so external fragmentation disappears
- Identical blocks can be **shared** across requests, making common prefixes nearly free
- In our worked example, paging served **713 concurrent conversations** where reservation served
  **71**
- More cache capacity means more scope for continuous batching to keep the batch full

## What's next

Both ideas are now clear. Time to start the server that implements them, drive it with concurrent
clients, and watch throughput and latency move in opposite directions on your own machine.


---

# Lesson 3.4 — Lab: Serve It

**Module 3: vLLM and Continuous Batching** · 14 minutes · Local Docker (CPU) + Colab (GPU)

---

## Introduction

Two lessons of theory. Now start the server, hit it with concurrent traffic, and watch the trade you
have been reading about happen.

The artifact you build here is the one the rest of the course deploys. From module 6 onward, "the
server" means this server.

> **📋 Read `assets/lab-environments.md` before starting** if you have not already. This lab is the
> first to use Docker and Colab, and it covers setup for both.

## Two paths, and why

This lab runs in two places, and both are worth doing:

| | **Path A — Local Docker** | **Path B — Colab GPU** |
|---|---|---|
| Hardware | Your CPU | Free T4 |
| Speed | Single-digit tok/s | Hundreds of tok/s |
| Shows you | The API, the settings, the curve shapes | The same effects at realistic scale |
| Time | ~8 min | ~6 min |

**Path A is the required one.** It teaches the server, the OpenAI-compatible API, and the
configuration surface — and the curve *shapes* you are looking for reproduce fine on CPU.

**Path B makes the effect dramatic.** On CPU the throughput gain from concurrency is visible; on a
T4 it is unmistakable. Path B also gives you a GPU baseline that modules 5 and 6 compare against.

> **Why Docker for the CPU path?**
>
> vLLM's CPU build is awkward to install directly and fails differently on Windows, macOS, and
> Linux. A container gives everyone the same known-good environment with one command.
>
> This is not a workaround. It is the same reason production uses containers — and it means module
> 6 will not be the first time you have run this server in one.

---

## The OpenAI-compatible API

vLLM serves the same request and response shapes as the commercial API you have already used.

This is not a convenience feature. It means:

- Existing clients, SDKs, and tooling work against your server unchanged
- Swapping between a commercial API and your own deployment is a base-URL change
- Module 7's build-versus-buy comparison is a genuine apples-to-apples measurement
- Your module 5 benchmark harness can measure a laptop container and a cloud endpoint with the
  same code

## The settings that matter

| Setting | Controls | The trade |
|---|---|---|
| **GPU memory utilization** | Fraction of VRAM given to weights + cache | Higher = more concurrency, less headroom before running out |
| **Max concurrent sequences** | Cap on the running set | Higher = more throughput, more per-request latency |
| **Max model length** | Longest sequence accepted | Lower = more cache blocks free for concurrency |

These are not three independent knobs. They are **three views of one memory budget**. Max model
length bounds the worst-case size of a single sequence; memory utilization determines how much total
cache you have; together they determine how many sequences can be admitted, which determines
throughput.

Lower your max model length and you serve more users. Raise it and you serve fewer, each holding a
longer conversation. That is a product decision wearing a configuration flag.

> **⚠️ Version note:** exact flag names change between vLLM releases. The setup guide pins the tested
> version. If a flag below is not recognized, check `vllm serve --help` — the *concepts* are stable
> even when the spellings are not.

---

# Path A — Local Docker (CPU)

## Exercise A1 — Start it and call it

```bash
docker run --rm -it \
    -p 8000:8000 \
    -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
    vllm/vllm-openai:latest \
    --model Qwen/Qwen2.5-1.5B-Instruct \
    --device cpu \
    --dtype float32 \
    --max-model-len 4096 \
    --max-num-seqs 32
```

The volume mount reuses the model you already downloaded rather than pulling another 3 GB. That is
lesson 6.2's "mount as a volume" weight strategy, used for real before you formally meet it.

> **Two things to expect.** The first start pulls the vLLM image, which is several gigabytes — this
> is the "image size becomes latency" point from module 6, arriving early. And `--dtype float32` is
> required because CPU FP16 support is limited, which means **these numbers are not comparable to
> your module 1 FP16 baseline.** Label the rows accordingly.

Send one request:

```bash
curl http://localhost:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "Qwen/Qwen2.5-1.5B-Instruct",
        "messages": [{"role": "user", "content": "Explain KV caching in two sentences."}],
        "max_tokens": 100
    }'
```

Then the same request through the OpenAI SDK:

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8000/v1",   # <-- the only difference
    api_key="not-needed",
)

response = client.chat.completions.create(
    model="Qwen/Qwen2.5-1.5B-Instruct",
    messages=[{"role": "user", "content": "Explain KV caching in two sentences."}],
    max_tokens=100,
)
print(response.choices[0].message.content)
```

That one-line swap is the compatibility point. Your laptop is now a drop-in replacement for a
commercial endpoint, as far as any client is concerned.

## Exercise A2 — The concurrency sweep

**This is the module's central experiment.**

Replay `assets/workload-fixture.json` — 50 requests with deliberately varied output lengths — at
concurrency **1, 5, 10, and 25**.

> Skip concurrency 50 on the CPU path. It takes a long time and adds nothing the first four levels
> have not already shown.

For each level record:

- Aggregate throughput (total tokens/sec across all requests)
- Per-request latency: p50, p90, p99

Chart throughput and p99 latency against concurrency on one plot with two y-axes.

**Expected shape:**

- Throughput rises steeply, then flattens
- p50 latency rises gently, then steeply
- The curves cross somewhere in the middle

That crossing region is the **knee** — the most useful operating point on the curve.

**Mark the knee and write down the concurrency it sits at.** Module 5 asks for it again, and the
capstone uses it.

The fixture has varied output lengths on purpose: lesson 3.2 established that continuous batching
recovers variance waste specifically. A uniform workload would show you almost nothing.

## Exercise A3 — Watch the scheduler

During the concurrency-25 run, poll the metrics endpoint:

```bash
curl http://localhost:8000/metrics
```

Record maximum running sequences, maximum queue depth, and peak KV cache utilization.

Then answer: **if KV cache utilization hit 100%, what limited your throughput — compute or memory?**

<details>
<summary>Discussion</summary>

If the cache was full and requests queued while the processor was not saturated, **memory capacity**
was the limit. The scheduler wanted to admit more sequences and could not find blocks for them.

The fix is not a faster processor. It is more cache — from quantizing the weights (module 4),
lowering max model length, or more memory.

If the cache had headroom and throughput still plateaued, the limit was elsewhere. Module 5 turns
this into a systematic procedure; you are doing it informally here because you now have the
counters.
</details>

## Exercise A4 — Tune for a goal

Two configurations, same hardware.

**Latency-first** — a low cap on concurrent sequences:

```bash
docker run --rm -it -p 8000:8000 \
    -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
    vllm/vllm-openai:latest \
    --model Qwen/Qwen2.5-1.5B-Instruct --device cpu --dtype float32 \
    --max-num-seqs 4
```

Measure p50 and p99 at concurrency 10.

**Throughput-first** — a high cap:

```bash
# same command, --max-num-seqs 64
```

Measure aggregate tokens/sec at concurrency 25.

Record both. Then write two sentences: **which would you deploy for an interactive chat product, and
which for an overnight batch summarization job?**

> The point is not that one configuration is better. It is that "which settings should I use?" is
> **unanswerable without knowing the workload.** Anyone offering you a universally optimal
> configuration is guessing about your traffic.

## Path A teardown

```bash
docker ps                    # confirm nothing unexpected is running
docker stop <container-id>   # if you did not use --rm
```

---

# Path B — Colab GPU

Same experiment, real hardware. Roughly six minutes once the runtime is up.

## Exercise B1 — Set up and verify

**Runtime → Change runtime type → T4 GPU → Save.**

Then verify — this is module 6's discipline arriving early, and it matters:

```python
import torch
print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0))
```

> **If this prints `False`, stop.** The runtime type did not take effect. Re-check it, restart the
> runtime, and verify again.
>
> Everything you measure otherwise would be CPU numbers wearing a GPU label — exactly the silent
> fallback that costs people days.

```python
!pip install -q vllm
```

## Exercise B2 — Serve and sweep

vLLM's Python API batches internally, which is the continuous batching from lesson 3.2 doing its
job. It is simpler than port-forwarding a server inside a notebook and measures the same thing.

```python
import json, time
from vllm import LLM, SamplingParams

llm = LLM(model="Qwen/Qwen2.5-1.5B-Instruct", max_model_len=4096)

fixture = json.load(open("workload-fixture.json"))
requests = fixture["requests"]

def sweep(batch_size):
    """Submit the fixture in batches of `batch_size` and time it."""
    prompts = ["the " * r["prompt_tokens"] for r in requests]
    params  = [SamplingParams(temperature=0, max_tokens=r["output_tokens"])
               for r in requests]

    start = time.perf_counter()
    total_tokens = 0
    for i in range(0, len(prompts), batch_size):
        outs = llm.generate(prompts[i:i + batch_size],
                            params[i:i + batch_size])
        total_tokens += sum(len(o.outputs[0].token_ids) for o in outs)
    elapsed = time.perf_counter() - start

    print(f"batch {batch_size:>3}: {total_tokens/elapsed:7.1f} tok/s  "
          f"({elapsed:.1f}s total)")

for size in (1, 5, 10, 25, 50):
    sweep(size)
```

**Expected shape:** throughput rises sharply from batch 1 to 10, then flattens. On a T4 the gain
from batch 1 to batch 25 is typically **an order of magnitude** — far more dramatic than Path A's
CPU numbers, because a GPU has enormous parallel capacity that a batch size of 1 leaves almost
entirely idle.

> **This is the module's thesis, measured.** Serving one request at a time wastes most of an
> expensive machine. That is why continuous batching exists.

## Exercise B3 — Record the GPU baseline

Add your best GPU throughput number to `results.md`, labelled clearly:

```markdown
| vLLM FP16 | Colab T4 | 30 | varied | | | | module 3, batch 25 |
```

**Copy it into your local file now.** Colab's filesystem is ephemeral, and a disconnect loses
everything in the runtime.

Compare against your module 1 laptop CPU baseline. The ratio is the first real indication of what
hardware is worth in this domain — and module 6 will produce a properly measured version of it.

## Path B teardown

> **Runtime → Disconnect and delete runtime**

Closing the browser tab does **not** release the GPU. The runtime keeps consuming your compute
allowance until it idles out roughly 90 minutes later.

Build this habit now. It is the same discipline as shutting down a paid instance, with your GPU
allowance in place of your credit card.

---

## Key takeaways

- vLLM serves an **OpenAI-compatible API** — existing clients work, and module 7's cost comparison
  becomes a fair measurement
- Running it in a container gave you a consistent environment across platforms, and a preview of
  module 6
- Memory utilization, max concurrent sequences, and max model length are **three views of one
  memory budget**
- Throughput rises with concurrency and flattens; latency rises then climbs sharply
- The **knee** is your capacity, and you choose which side to operate on deliberately
- Queue depth and cache utilization tell you *why* you are limited, not just that you are
- **The concurrency effect is far larger on GPU** — a batch of one leaves most of the hardware idle
- There is no configuration best for both interactive and batch workloads
- CPU float32 numbers are **not** comparable to your FP16 baseline; label them

## What's next

Everything in this module made better use of the memory bandwidth you have. Nothing changed how much
data has to move.

Module 4 does the other thing: it makes the model smaller, so there is less to move. It is the
largest single lever in the course — and the only one that can damage your model's output, which is
why half that module is about proving what it cost.


---

# Module 3 Quiz — vLLM and Continuous Batching

**8 questions · ~25 minutes · Open notes**

---

## Question 1 — Calculation

Four requests are served with static batching, capacity 4. Their output lengths are:

```
40   60   90   300
```

**a)** How many useful tokens are produced?
**b)** How many slot-steps do you pay for?
**c)** What is the utilization?
**d)** Which request had the worst experience relative to the work it required, and why?

---

## Question 2 — Prediction with reasoning

You switch a workload from static to continuous batching, capacity 8.

For each case, predict the wall-clock improvement and justify it in one sentence.

**a)** 8 requests, all exactly 150 tokens. No queue.
**b)** 8 requests with lengths `[15, 20, 25, 30, 400, 410, 420, 430]`. No queue.
**c)** 200 requests with widely varying lengths, arriving continuously.

---

## Question 3 — Multiple choice

Which property of a workload determines how much continuous batching improves throughput?

- **A.** The average output length
- **B.** The variance in output length
- **C.** The total number of requests
- **D.** The average prompt length

---

## Question 4 — Calculation

A GPU has **12 GB free** after loading weights. KV cache is **28 KB per token**. Average
conversation length is **500 tokens**. `max_model_len` is **8,192**.

**a)** How many total tokens of cache fit?
**b)** How many concurrent conversations under PagedAttention?
**c)** How many under fixed reservation at `max_model_len`?
**d)** State the ratio and explain in one sentence why it is so large.

---

## Question 5 — Calculation

Block size is 16 tokens. Compute blocks used and tokens wasted for sequences of:

- 33 tokens
- 80 tokens
- 200 tokens

---

## Question 6 — Diagnosis

Your vLLM server shows, under load:

```
running sequences:     6
waiting queue depth:   19
KV cache utilization:  100%
GPU compute util:      31%
```

**a)** What is limiting throughput?
**b)** Name three changes that would help, and state what each costs.
**c)** Which one increases capacity rather than merely rationing it?

---

## Question 7 — Scenario

You are asked to configure one vLLM deployment that must serve **both**:

- An interactive chat interface where users watch text stream in
- An overnight batch job summarizing 50,000 documents

Your colleague suggests finding "the optimal settings."

Write a two-sentence response.

---

## Question 8 — Short answer

Your application sends every request with the same 800-token system prompt, followed by a short
user question.

**a)** Which PagedAttention feature makes this much cheaper than it appears?
**b)** What design guidance follows from it?

---
---

# Answer Key

## Question 1

**a)** `40 + 60 + 90 + 300 = 490` useful tokens

**b)** The batch runs until the longest finishes: `4 slots × 300 steps = 1,200` slot-steps

**c)** `490 ÷ 1,200 = 40.8%` utilization

**d)** **The 40-token request.** It finished after 40 steps but occupied its slot for all 300,
computing padding for 260 of them. Its user waited the full batch duration for the shortest answer
in the group — **the fastest request got the slowest experience.**

*Tests: LO2 — the arithmetic that motivates continuous batching.*

## Question 2

**a) No improvement — 1.00×.** Zero variance in output length means no slot ever frees early, so
there is no waste to recover.

**b) No wall-clock improvement, but utilization rises sharply.** Four requests finish by step 30
while the batch runs 430 steps, so utilization goes from ~28% to 100%. But with **no queue**, the
freed capacity has nothing to do — the 430-token request still takes 430 steps. Continuous batching
frees capacity; it does not accelerate an existing request.

**c) Substantial improvement, likely 2× or more.** Widely varying lengths mean large recoverable
waste, and a continuous arrival stream means there is always something waiting to fill a freed
slot. This is the case continuous batching was built for.

Full marks on **b** require noting the utilization/wall-clock distinction. It is the module's most
commonly missed point.

*Tests: LO2 — including the case where the honest answer is "it does nothing."*

## Question 3 — **B. The variance in output length**

Static batching wastes time when requests finish at different moments. Uniform workloads waste
nothing and gain nothing.

- **A** is the distractor. Two workloads with identical averages can have utilizations of 100% and
  17%
- **C** affects total time, not the efficiency of batching
- **D** affects prefill cost, not the decode-phase slot waste continuous batching addresses

*Tests: LO2 — the generalizing insight.*

## Question 4

**a)** `12e9 ÷ 28,672 ≈ 418,500 tokens`

**b)** `418,500 ÷ 500 ≈ 837 concurrent conversations`

**c)** Reserved per slot: `8,192 × 28,672 ≈ 235 MB`. So `12e9 ÷ 235e6 ≈ 51 slots`

**d)** **About 16×.**

Under reservation, every slot is sized for the maximum possible conversation (8,192 tokens) even
though the average conversation is 500 — so roughly 94% of every reservation is never used.
PagedAttention allocates blocks as tokens are actually generated, so a 500-token conversation
consumes about 500 tokens' worth of memory.

*Tests: LO1 — the capacity consequence, which is why the technique exists.*

## Question 5

| Sequence | Blocks | Capacity | Wasted |
|---|---|---|---|
| 33 tokens | `ceil(33/16) = 3` | 48 | **15** |
| 80 tokens | `ceil(80/16) = 5` | 80 | **0** |
| 200 tokens | `ceil(200/16) = 13` | 208 | **8** |

Total: 21 blocks, 336 tokens of capacity for 313 tokens of content — **93% efficient**.

Note that waste is bounded at **15 tokens per sequence** regardless of sequence length, which is
the property that makes paging work. Under reservation at 8,192 these three sequences would have
consumed 24,576 tokens of capacity for the same 313 tokens of content.

*Tests: LO1 — the block model applied.*

## Question 6

**a) Memory capacity.** KV cache at 100% with compute at 31% and a deep queue means the scheduler
wants to admit more sequences and cannot find blocks for them. The GPU is idle because it has
nothing more it is allowed to work on.

**b)** Three changes:

- **Reduce `max_model_len`** — frees blocks by lowering the per-sequence worst case. Costs: shorter
  maximum conversations
- **Reduce `max_num_seqs`** — makes the server queue gracefully instead of thrashing. Costs:
  nothing gained in throughput; this manages the symptom
- **Quantize the weights** — frees VRAM that becomes cache. Costs: some quality degradation, which
  must be measured
- **Rent a GPU with more VRAM.** Costs: money

**c) Quantization** (or more VRAM). The others ration existing capacity; quantization creates more
of it by shrinking the weights, which is module 4's technique arriving as a module 3 fix.

*Tests: LO4 and LO1 — reading scheduler metrics and prescribing.*

## Question 7

Model answer:

> *There are no optimal settings for both — throughput and per-request latency trade against each
> other, so a configuration tuned for the batch job's throughput will make chat responses
> noticeably slower, and vice versa. I would run two deployments with different `max_num_seqs`
> settings against the same model, or schedule the batch job for a window when chat traffic is
> low and reconfigure for it.*

Full marks require: naming the trade explicitly, and proposing a concrete resolution rather than
just identifying the problem.

*Tests: LO4 — articulating why a single answer does not exist.*

## Question 8

**a) Prefix sharing.** Identical leading tokens produce identical keys and values, so PagedAttention
lets every concurrent request point at the **same physical blocks** for the shared 800-token
prefix, with copy-on-write when they diverge. Stored once rather than once per request.

At 28 KB/token, that prefix is ~22 MB. With 100 concurrent requests, sharing saves roughly 2.2 GB.

**b) Put shared content at the front of the prompt.** The shared prefix must be a genuine
prefix — identical from token zero. Placing the system prompt and any few-shot examples first, and
the variable user content last, maximizes what can be shared. Interleaving user-specific content
early destroys the benefit.

*Tests: LO1 — a production design lever that follows from the memory model.*


---

# Lesson 4.1 — Why Smaller Weights Run Faster

**Module 4: Quantization** · 12 minutes · CPU

---

## Introduction

Modules 2 and 3 made better use of the bytes being moved. This module removes bytes.

It is the single largest lever in the course — a four-fold reduction in model size is routine —
and it is the only one that can damage your model's output. So the module has two jobs, and the
second one matters more: shrink the model, then **prove what the shrinking cost**.

This lesson is about why it works, because understanding the mechanism tells you exactly when it
will help and when it will not.

## It all comes from one formula

Module 1, lesson 1.2:

> **📐 Formula**
>
> `decode ceiling (tokens/sec) ≈ memory bandwidth ÷ weight bytes`

Weight bytes is in the **denominator**. Halve it, and the ceiling doubles.

That is the entire mechanism. State it plainly before any format detail:

> **Quantization speeds up decode primarily because there is less to read — not because the
> arithmetic is faster.**

This surprises people. The intuition is that integer math is quicker than floating-point math, so
smaller numbers must compute faster. On modern hardware that is a secondary effect at best, and on
some hardware INT4 weights are converted back to a floating-point format *before* being multiplied
— which means the arithmetic is arguably doing more work, not less.

The win is still real and still large. The expensive part was never the multiply. It was the trip
from memory.

## Which is why it helps decode, not prefill

Here is the consequence that separates people who understand this from people who apply it
blindly.

**Decode is memory-bandwidth-bound.** It reads every weight to produce one token, so fewer bytes
means directly faster. Quantization helps enormously.

**Prefill is compute-bound.** It does plenty of arithmetic per byte loaded — the processor is
genuinely busy, not waiting. Loading fewer bytes does not unblock anything that was blocked.
Quantization helps much less.

> **⚠️ Common mistake: optimizing the wrong bottleneck**
>
> Someone running a classification workload — 2,000 tokens in, one token out — quantizes to INT4,
> measures, and finds almost no speedup. They conclude quantization does not work, or that they
> did it wrong.
>
> Neither. They optimized a phase that was not the bottleneck. That workload is essentially all
> prefill, and prefill is not bandwidth-limited.
>
> **Check which phase dominates before you expect a win.** Module 1, lesson 1.1 taught you how.

## The numbers for our model

Extend the table you already have. At 50 GB/s of memory bandwidth:

| Format | Bytes/param | Weights | Ceiling |
|---|---|---|---|
| FP16 | 2 | 3.08 GB | ~16 tok/s |
| INT8 | 1 | 1.54 GB | ~32 tok/s |
| INT4 | 0.5 | 0.77 GB | ~65 tok/s |

Four times smaller, four times the ceiling. Then the honesty caveat, which belongs in the lesson
and not in a footnote:

> **⚠️ Real INT4 models do not hit 4×**
>
> Three reasons:
>
> 1. Quantized formats store **scale and zero-point metadata** alongside the small integers. That
>    metadata is real bytes and it is not free
> 2. Some layers are commonly left at **higher precision** because they are small and
>    disproportionately sensitive
> 3. **Dequantization costs something** — unpacking 4-bit values into something the arithmetic
>    units can use takes work
>
> A realistic expectation from INT4 is **2.5× to 3.5×**, not 4×.
>
> If you were promised 4× and measure 3×, you will think you failed. You did not. If you were told
> 2.5–3.5× and measure 3×, you have confirmed the theory.

## The other two wins

Speed is the headline. Two more benefits matter operationally.

**The model fits on cheaper hardware.** A 7B model in FP16 needs 14 GB of weights and will not fit
a 16 GB GPU with room to serve anyone. In INT4 it needs 3.5 GB and fits comfortably. That is a
different price tier of machine.

**Freed memory becomes KV cache, which becomes concurrency.** This is the one people forget, and
module 3 explains why it matters.

On a 16 GB GPU serving our model:

```
FP16:  16 − 3.08 = 12.92 GB free  →  12.92e9 ÷ 28,672 ≈ 450,000 tokens of cache
INT4:  16 − 0.77 = 15.23 GB free  →  15.23e9 ÷ 28,672 ≈ 531,000 tokens of cache
```

About 81,000 extra tokens of cache — roughly 200 more concurrent 400-token conversations, bought
alongside the speedup rather than instead of it.

And it becomes a third thing in module 7: a 0.77 GB model **loads far faster** than a 3.08 GB one,
which cuts cold-start time, which cuts cost on scale-to-zero deployments. One technique, three
payoffs, in three different modules.

## Practice

### 1. Recompute your own ceilings

Using your machine's memory bandwidth from module 1, calculate your predicted **INT8** and
**INT4** ceilings for Qwen2.5-1.5B.

Write both down. Lesson 4.4 measures against them.

### 2. The prefill question

You run a document classification service: **2,000-token inputs, one-token outputs**. You quantize
to INT4. Estimate the speedup.

<details>
<summary>Answer</summary>

**Small — likely well under 1.5×.**

The workload is essentially all prefill, which is compute-bound. The bandwidth effect that drives
quantization's speedup has almost nothing to act on, because there is only one decode step.

You will still gain something: a smaller memory footprint means better batching and more
concurrent documents in flight, and the single prefill pass does read the weights once. But the
dramatic decode speedup simply does not apply to a workload with no meaningful decode phase.

**This is the most valuable question in the lesson.** If you can answer it, you will not waste a
week quantizing a service that needed a faster processor.
</details>

### 3. The concurrency question

Quantizing your model frees **2 GB** of VRAM. At 28 KB per token and an average conversation of
400 tokens, how many more concurrent conversations can you serve?

<details>
<summary>Answer</summary>

```
2e9 bytes ÷ 28,672 bytes/token ≈ 69,700 additional tokens of cache
69,700 ÷ 400 tokens per conversation ≈ 174 more concurrent conversations
```

On a machine that might previously have served a few hundred, that is a substantial capacity
increase — obtained without renting anything.
</details>

## Key takeaways

- Decode is memory-bandwidth-bound; **smaller weights raise the ceiling proportionally**
- The speedup comes from moving fewer bytes, **not** from faster arithmetic
- **Prefill-heavy workloads benefit much less** — identify your dominant phase first
- Expect **2.5–3.5× from INT4**, not the theoretical 4×, because of metadata, sensitive layers
  kept at higher precision, and dequantization cost
- Freed memory becomes KV cache, which becomes concurrency
- Smaller models also load faster, which becomes money in module 7

## What's next

"Smaller" is not one thing. There are several ways to spend fewer bits, they differ in more than
size, and choosing one requires knowing what your hardware can actually execute natively.


---

# Lesson 4.2 — The Format Landscape

**Module 4: Quantization** · 12 minutes · CPU

---

## Introduction

You know why fewer bytes is faster. Now: which fewer bytes?

There are half a dozen number formats in common use for inference, they are not simply ordered
from worse to better, and the wrong choice for your hardware can be slower than not quantizing at
all. This lesson gives you enough to choose one and enough to know what to verify.

## What a number format has to pay for

Any format spends its bit budget on two things:

- **Range** — how large and how small a value it can represent
- **Precision** — how finely it distinguishes nearby values

Every format is a decision about how to split those. A format with wide range and coarse precision
handles extreme values gracefully and rounds everything aggressively. A format with narrow range
and fine precision is exact until something overflows and becomes infinity.

That framing is enough. You do not need the bit layouts.

## The formats

| Format | Bytes | The one-line story |
|---|---|---|
| **FP32** | 4 | Full precision. Training's default. Rarely used for inference now |
| **FP16** | 2 | Half precision. The inference default. Narrow range — can overflow |
| **BF16** | 2 | Same size as FP16, same *range* as FP32, less precision. Overflows less. Needs newer hardware |
| **FP8** | 1 | Recent. Excellent where supported natively, unhelpful where not |
| **INT8** | 1 | Integers plus a scale factor. Broad, mature hardware support |
| **INT4** | 0.5 | Aggressive. Biggest win, largest quality risk, method choice matters most |

The FP16/BF16 pair is worth a moment. Same size, different split: BF16 sacrifices precision to
match FP32's range, which makes it much harder to overflow. That is why it became popular for
training, where values swing widely. For inference either is usually fine.

## How integer formats actually work

This is the idea to retain:

> An integer format stores small whole numbers plus a **scale factor** — a floating-point
> multiplier that maps them back to real values.

The trick that makes it viable: weights within a small group tend to have similar magnitudes. So
one scale factor can serve a whole group accurately, and you pay for it once rather than per
weight.

That is why **group size** appears in every quantization configuration.

- **Smaller groups** — more scale factors, better accuracy, larger files
- **Larger groups** — fewer scale factors, more error, smaller files

Group size 128 is the common default. And this metadata is exactly why an INT4 file is not
precisely one quarter the size of the FP16 original — the scales and zero points are real bytes.

## The hardware warning

> **⚠️ A format your hardware does not support natively must be emulated**
>
> The weights get unpacked and converted into something the arithmetic units can actually use,
> every time they are read.
>
> Sometimes that is still a clear win, because the bandwidth saved exceeds the conversion cost.
> Sometimes it is a loss, and the quantized model runs slower than the original.
>
> **The rule is procedural, not memorized: check what your target hardware supports, then
> measure.** Specific hardware generations and their format support change every year. A list
> memorized today is wrong next year; the habit of checking is permanent.

## Not everything gets quantized

Real quantization pipelines leave some parts alone. Embedding tables, normalization parameters,
and often the output projection are commonly kept at higher precision, because they are small
relative to the whole model and disproportionately sensitive to error.

This is a third reason real files exceed the theoretical size, alongside metadata and dequantization
overhead. It is also a hint about what quantization damages: not everything is equally fragile.

## Watching a group get quantized

Eight weights, quantized to INT4 (16 possible values, 0–15).

```
original:  0.42  -0.31   0.18  -0.07   0.55  -0.48   0.29   0.11

max absolute value = 0.55
scale = 0.55 / 7  = 0.0786        (7 = half the 4-bit range, signed)

quantized (round(w / scale)):
             5     -4      2      -1      7     -6      4      1

reconstructed (q × scale):
          0.393  -0.314  0.157  -0.079  0.550  -0.471  0.314  0.079

error:    0.027   0.004  0.023   0.009  0.000   0.009  0.024   0.031
```

Maximum error: about 0.031. Small relative to the values, and this is what "quantization error"
means concretely — every weight is now the nearest representable value rather than the exact one.

### Now add an outlier

Same group, but one weight is much larger:

```
original:  0.42  -0.31   0.18  -0.07   4.80  -0.48   0.29   0.11

max absolute value = 4.80
scale = 4.80 / 7 = 0.686          <-- seven times coarser

quantized:   1      0      0      0      7     -1      0      0

reconstructed:
          0.686   0.000  0.000   0.000  4.802 -0.686  0.000  0.000

error:    0.266   0.310  0.180   0.070  0.002  0.206   0.290  0.110
```

Look at what happened. One large value forced the scale coarse, and **four of the eight weights
collapsed to zero**. The outlier itself is represented almost perfectly. Everything around it was
destroyed.

Error went from ~0.03 to ~0.31 — a factor of ten — and the model's original weights were not
unusual. They were just sharing a group with something big.

Hold that thought. It is the entire motivation for one of the methods in the next lesson.

## Practice

### 1. Size arithmetic

A **7B model**. Compute the weight size in FP16, INT8, INT4, and INT4 with roughly 12% metadata
overhead.

Which fit on a **16 GB GPU** that needs 3 GB reserved for KV cache and activations?

<details>
<summary>Answer</summary>

```
FP16:              7e9 × 2    = 14.0 GB
INT8:              7e9 × 1    =  7.0 GB
INT4:              7e9 × 0.5  =  3.5 GB
INT4 + metadata:   3.5 × 1.12 ≈  3.9 GB
```

With 3 GB reserved, you have 13 GB for weights.

- **FP16 (14 GB)** — does not fit. Not close
- **INT8 (7 GB)** — fits, with 6 GB of headroom
- **INT4 (3.9 GB)** — fits, with 9.1 GB of headroom

The headroom is the interesting column. INT8 and INT4 both "fit," but INT4 leaves 50% more room
for KV cache, which module 3 established translates directly into concurrent users.
</details>

### 2. Format selection

For each target, pick a format and — more importantly — state what you would verify first:

1. A CPU-only server
2. A current NVIDIA data-centre GPU
3. An older consumer GPU

<details>
<summary>Answers</summary>

1. **CPU-only:** INT8 or INT4 via GGUF (next lesson). Verify that your CPU's instruction set
   accelerates the integer operations you are asking for, and benchmark against FP16 rather than
   assuming
2. **Current data-centre GPU:** FP8 or INT4 with AWQ. Verify native FP8 support on your specific
   generation — this is exactly where "check, do not assume" applies
3. **Older consumer GPU:** INT4 via a well-supported method. Verify that the format is not being
   emulated so heavily that you lose the bandwidth gain

The **verification step is the graded part** in every case. The format choice is a starting
hypothesis.
</details>

### 3. Group size judgment

Would group size **8** be better than group size 128?

<details>
<summary>Answer</summary>

More accurate, yes — sixteen times as many scale factors means each one fits its group much more
tightly, and the outlier problem above becomes much less damaging.

But: sixteen times more metadata, a noticeably larger file, and more dequantization work per
weight read. You are giving back some of the bandwidth saving you quantized to obtain.

Whether it is better depends entirely on whether the accuracy at group size 128 was insufficient
**for your use case**. And you can only know that by measuring — which is lesson 4.4.
</details>

## Key takeaways

- Formats trade **range** against **precision** within a fixed bit budget
- Integer formats store small integers plus a **per-group scale factor**
- **Group size** trades accuracy against metadata overhead; 128 is a common default
- Unsupported formats are **emulated**, which may or may not still be a win — verify on your
  hardware
- Sensitive layers are often left at higher precision, so real files exceed theoretical sizes
- **A single outlier in a group can destroy the precision of every other weight in it**

## What's next

Knowing you want INT4 does not tell you which weights get which scale, or how to protect the ones
that matter. That is where the quantization methods differ — and one of them exists specifically
because of the outlier you just watched cause damage.


---

# Lesson 4.3 — Methods and Calibration

**Module 4: Quantization** · 13 minutes · CPU

---

## Introduction

Lesson 4.2 ended with a group of weights ruined by a single outlier. The methods in this lesson
are, more than anything else, different answers to that problem.

You also need to meet calibration — the step that decides what the scale factors actually are, and
the step whose failure mode is the nastiest in this module, because it produces a model that
works, sounds fine, and is quietly worse.

## Two ways to quantize, and why we only need one

**Quantization-aware training (QAT)** trains the model with quantization simulated in the loop, so
the weights learn to be robust to it. Better results, especially at INT4 and below. Requires a
full training pipeline, training data, and substantial compute.

**Post-training quantization (PTQ)** takes a finished model and converts it. Minutes to hours. No
training data, no gradients, no pipeline.

This course uses PTQ exclusively, because PTQ is what essentially everyone deploying an
open-weights model does. You did not train the model; you cannot retrain it; you convert it.

That is the whole comparison. Moving on.

## Calibration

> **Calibration** is running a sample of representative data through the model and recording the
> range of values each layer actually sees, so the quantizer can choose scale factors that fit
> real activations rather than theoretical worst cases.

Without calibration, a quantizer has to assume the worst about what values might flow through. With
it, it knows what values *do* flow through, and can spend its limited precision where the data
actually lives.

Two properties of a good calibration set, and people get them wrong in opposite directions.

**It must be representative.** Calibrate on English news articles and deploy on Python code, and
the quantizer has learned the wrong value ranges. The model will still work. It will be quietly
worse on the thing you actually do.

**It must be sufficient but not large.** A few hundred samples is typically enough. Thousands
mostly cost time. This surprises people who expect a dataset-scale requirement — calibration is
measuring distributions, not learning, and distributions converge quickly.

> **⚠️ The failure mode that should worry you**
>
> A badly calibrated model does not crash. It does not throw a warning. It does not appear in your
> logs.
>
> It produces fluent, confident, slightly worse output. Every response looks reasonable. The
> degradation is only visible if you measure it deliberately against a set of prompts with known
> good answers.
>
> That measurement is lesson 4.4, and it is the only defence there is.

## The three methods

### GPTQ

Quantizes the model **layer by layer**, and — this is the clever part — after quantizing each
group of weights, it adjusts the *remaining* un-quantized weights to compensate for the error just
introduced. Errors do not accumulate; they get partially absorbed by the weights that follow.

Needs calibration data and a GPU to run the quantization itself (the conversion is compute-heavy,
even though the result runs anywhere). Strong INT4 quality.

**Reach for it when:** you are serving on GPU and can afford a one-time conversion that takes real
compute.

### AWQ — activation-aware weight quantization

Start from lesson 4.2's outlier. AWQ's observation is that **not all weights matter equally** — a
small fraction of them, identifiable by looking at the activations that flow through them, have
outsized influence on the output.

So AWQ protects those weights, scaling the rest to accommodate. Rather than letting one important
weight ruin its group's precision, it restructures so the important weights keep their fidelity.

Fast to apply, strong quality, and widely supported by serving engines including vLLM.

**Reach for it when:** you are serving on GPU and want a good default. This is the usual answer.

### GGUF

The format used by the llama.cpp family. Not a single quantization method but a container
supporting a range of quantization levels, with names like `Q4_K_M` — the number is bits per
weight, the suffix indicates the variant and how much of the model is kept at higher precision.

Outstanding CPU support, broad tooling, trivial to run locally.

**Reach for it when:** you are deploying to CPU, running locally, or targeting edge devices. This
is our lab environment, so it is what module 4's lab uses.

## The selection rule

> **CPU, local, or edge → GGUF.**
> **GPU serving → AWQ, or GPTQ if you want to invest more in the conversion.**

That is enough to make a defensible choice for any deployment in this course.

One practical note: **pre-quantized versions of popular models are published on model hubs**, and
downloading one is a completely legitimate production choice. You should still quantize a model
yourself at least once — which is what the lab does — so you understand what you are downloading
and can evaluate whether someone else's calibration suited your use case.

## Doing an AWQ conversion

```python
from awq import AutoAWQForCausalLM
from transformers import AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
OUTPUT = "qwen-awq-int4/"

model = AutoAWQForCausalLM.from_pretrained(MODEL_ID)
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

quant_config = {
    "w_bit": 4,          # 4-bit weights
    "q_group_size": 128, # lesson 4.2's group size
    "zero_point": True,
    "version": "GEMM",
}

# calib_data should REPRESENT YOUR DEPLOYMENT DISTRIBUTION.
# A few hundred samples is enough; matching the domain matters far more
# than the count.
model.quantize(tokenizer, quant_config=quant_config)

model.save_quantized(OUTPUT)
tokenizer.save_pretrained(OUTPUT)
```

> This takes several minutes and prints little. It has not hung.

Check the output: the directory should be roughly a quarter the size of the original, plus
metadata, and the config file records the bit width and group size you chose — worth reading, since
it is what a serving engine reads to know how to load the weights.

## Doing a GGUF conversion

```bash
# Convert to GGUF at full precision first
python llama.cpp/convert_hf_to_gguf.py \
    Qwen/Qwen2.5-1.5B-Instruct \
    --outfile qwen-f16.gguf \
    --outtype f16

# Then quantize to the level you want
./llama.cpp/llama-quantize qwen-f16.gguf qwen-q8.gguf  Q8_0
./llama.cpp/llama-quantize qwen-f16.gguf qwen-q4.gguf  Q4_K_M
```

Reading the level names:

- **`Q8_0`** — 8 bits per weight, simple scheme. Very close to the original in quality
- **`Q4_K_M`** — 4 bits, "K-quant" scheme, Medium variant. Keeps some tensors at higher precision.
  A common default and the one we use

> **⚠️ Version warning**
>
> This ecosystem moves faster than anything else in the course — tool names, script paths, and
> level names all change. The setup guide pins tested versions. If a command above does not exist,
> check the current documentation rather than assuming your installation is broken.

## Practice

### 1. Choose a method

Pick a method and format for each, with one sentence of justification:

1. A CPU laptop application
2. vLLM on an A100
3. A Raspberry Pi
4. A Windows machine with a consumer GPU

<details>
<summary>Answers</summary>

1. **GGUF, `Q4_K_M`.** CPU is exactly what llama.cpp is built for
2. **AWQ INT4.** Widely supported by vLLM, strong quality, fast to apply
3. **GGUF, an aggressive level like `Q4_0`.** Memory is the binding constraint; take the size
   reduction and measure whether quality survives
4. **AWQ or GGUF, and measure both.** Consumer GPU support varies by generation — this is lesson
   4.2's "check, do not assume" case
</details>

### 2. Diagnose a calibration failure

A team quantized their model using general web text as calibration data. It performed fine in
testing. Customers now report degraded quality specifically on medical-terminology queries.

What happened, and what would you change?

<details>
<summary>Answer</summary>

**The calibration data did not represent the deployment distribution.** Medical text produces
different activation patterns than general web text, so the scale factors were fitted to ranges
the production traffic does not actually produce. Precision is being spent in the wrong places.

**The fix:** re-calibrate on a sample of real production queries — a few hundred is enough — and
re-quantize.

The detail worth noticing: **"it passed testing" is entirely consistent with this failure.**
Testing presumably used the same general-purpose prompts as the calibration set, so it exercised
exactly the distribution the model was tuned for. An evaluation set that does not match production
cannot detect a calibration mismatch with production.
</details>

### 3. Predict before you measure

Will INT4 quantization of a **1.5B** model be noticeably worse than FP16 on:

- Simple factual questions?
- Multi-step arithmetic?

<details>
<summary>Answer</summary>

**Factual questions: probably fine.** Recall is fairly robust to quantization noise.

**Multi-step arithmetic: expect real degradation.** Reasoning-style tasks are where quantization
damage shows up first, because a small error early in a chain compounds through every subsequent
step.

And note the model size. **Small models degrade more than large ones under aggressive
quantization** — a 70B model has enough redundancy to absorb the noise; a 1.5B model has much less
slack.

The critical point: **fluency survives long after capability degrades.** A badly quantized model
still writes well-formed sentences. It just gets more of them wrong. Anyone judging quantization
quality by reading a few outputs will conclude everything is fine.

Lesson 4.4 tests this prediction directly, with a prompt set built to detect exactly this.
</details>

## Key takeaways

- This course uses **post-training quantization**; QAT exists and needs a training pipeline
- **Calibration** learns real activation ranges — the sample must match the deployment
  distribution
- A few hundred representative samples is usually enough
- **Bad calibration degrades quality silently.** No error, no warning, just worse answers
- **GPTQ** compensates layer by layer; **AWQ** protects the weights that matter most; **GGUF** is
  the CPU and local champion
- CPU and local → GGUF. GPU serving → AWQ
- Small models are more fragile under aggressive quantization than large ones
- Reasoning degrades before instruction-following, which degrades before fluency

## What's next

Every claim in this module is now testable on your own machine. Quantize the model, measure what
you gained — and then do the part that separates engineering from optimism, and measure what you
lost.


---

# Lesson 4.4 — Lab: Shrink It and Prove It

**Module 4: Quantization** · 13 minutes · CPU

---

## Introduction

Two measurements, not one.

Everyone measures the speedup. It is easy, it is satisfying, and it produces a number you want to
share. Far fewer people measure the quality cost, because it takes deliberate effort and the
result is often unwelcome.

This lab does both. The second half is what makes the first half trustworthy.

## How to evaluate quality

**Perplexity is a smoke test, not an answer.**

Perplexity measures, roughly, how surprised the model is by text it should find unsurprising.
Lower is better. It is cheap to compute and it will catch catastrophic damage immediately.

Its limitation: it measures *language modelling on a text sample*, not whether the model can still
do your job. A model can hold perplexity nearly constant while losing the ability to follow a
format or complete a chain of arithmetic. Use perplexity to catch disasters quickly; do not use it
to make a decision.

**Task evaluation is the real answer.**

Fix a set of prompts. Run them through every variant. Score the outputs with a consistent rule.
Compare.

The prompt set has to exercise what your deployment actually needs — which is why the fixture for
this lab is deliberately structured rather than arbitrary.

## The evaluation set

Thirty prompts, three categories of ten, supplied as `eval-prompts.json`:

**10 factual recall** — short, checkable answers.
*"What is the capital of Australia?"* → `Canberra`. Scored by exact match on the key term.

**10 instruction-following** — format compliance.
*"Reply with valid JSON containing keys 'name' and 'year'."* → scored by whether the output parses
and has the right keys. *"Answer in exactly three words."* → scored by word count.

**10 multi-step reasoning** — small arithmetic and logic problems.
*"A shop sells pens at 3 for £2. How much for 12 pens?"* → `£8`. Scored by exact match on the
final number.

> **Why three categories?**
>
> If the evaluation contained only factual recall, INT4 would look free — recall is the robust
> case. The reasoning subset is where the cost shows up.
>
> **Building an evaluation that is capable of detecting a problem is the professional skill on
> display here.** An eval that always passes tells you nothing.

Each prompt ships with an expected answer and a scoring rule simple enough to apply consistently.
`score_eval.py` runs the set and produces the table.

## Exercise 1 — Quantize

Produce INT8 and INT4 GGUF variants of Qwen2.5-1.5B using the commands from lesson 4.3.

Record, for each: **conversion wall time** and **resulting file size**.

```
FP16 baseline    3.08 GB
Q8_0             ______ GB     conversion time ______
Q4_K_M           ______ GB     conversion time ______
```

Compare the actual sizes against the theoretical 1.54 GB and 0.77 GB. The gap is the metadata and
higher-precision layers from lesson 4.2, made visible.

> **⚠️ GGUF is a CPU format. You will need a second variant for deployment.**
>
> This lab uses GGUF because you are on a laptop and llama.cpp is the right tool there. But GGUF is
> not what vLLM serves — and vLLM is the server you containerize in module 6 and deploy in modules
> 7 and 8.
>
> **The format and the engine are a pair:**
>
> | Engine | Quantization format | Where it appears in this course |
> |---|---|---|
> | llama.cpp | GGUF | Modules 4–5, CPU labs |
> | vLLM | AWQ or GPTQ | Modules 6–8, GPU deployment |
> | ONNX Runtime | its own INT8 quantization | Module 2 |
>
> **You do not need to produce the AWQ variant now.** AWQ quantization itself requires a GPU to
> run, and you will have one in module 6 — lesson 6.4's lab opens with the conversion step.
>
> What matters here is that you understand the pairing, because "I quantized the model" is
> incomplete information. The right question is always **quantized to what format, for which
> engine.**

## Exercise 2 — Measure the gain

Run the **module 1 benchmark script, unchanged** — same warmup discipline, same repeats — against
FP16, INT8, and INT4.

Record TTFT, TPOT, tokens/sec, load time, and file size. Add three rows to `results.md`.

Then compare each measured rate against the ceiling you calculated in lesson 4.1's practice:

```
              ceiling      measured     ratio
FP16          16 tok/s     ______       ______
INT8          32 tok/s     ______       ______
INT4          65 tok/s     ______       ______
```

Same reading rule as module 1: **0.3 to 0.9 is healthy. Above 1.0 means your arithmetic is wrong.**

And check the headline number against lesson 4.1's stated expectation: your INT4 speedup over FP16
should land somewhere around **2.5× to 3.5×**. If it did, the theory held.

## Exercise 3 — Measure the cost

Run all 30 evaluation prompts through all three variants. Score them.

```bash
python score_eval.py --model qwen-f16.gguf   --out eval-fp16.json
python score_eval.py --model qwen-q8.gguf    --out eval-int8.json
python score_eval.py --model qwen-q4.gguf    --out eval-int4.json
python score_eval.py --report eval-*.json
```

Produce the table:

| Variant | Factual /10 | Instruction /10 | Reasoning /10 | Total /30 |
|---|---|---|---|---|
| FP16 | | | | |
| INT8 | | | | |
| INT4 | | | | |

**Expected shape:** factual scores hold nearly constant. Instruction-following slips slightly.
Reasoning drops most, and INT4 drops more than INT8.

> **Read this carefully**
>
> You are measuring the **magnitude** of degradation on your own model. You are not trying to
> reproduce a specific number.
>
> If your reasoning scores do not drop, that is a legitimate result worth reporting — not a failed
> lab. Small evaluation sets are noisy, and ten reasoning prompts is a small set. Note it and move
> on.
>
> What you should *not* do is conclude from a single reading of a few outputs that everything is
> fine. That is exactly the mistake this exercise exists to prevent.

## Exercise 4 — Make the call, twice

### Scenario A: a customer-facing chatbot

Interactive. Users wait for responses. Wrong answers reach customers.

Which variant would you deploy? Write two sentences citing **your own numbers** for both speed and
quality.

### Scenario B: an offline summarization pipeline

Ten thousand documents processed overnight. Nobody is waiting. Compute cost matters. Outputs are
reviewed before use.

Which variant now? And why?

<details>
<summary>Discussion</summary>

You should reach **different answers**, and that is the entire point of the pairing.

Scenario A weighs quality heavily — a wrong answer reaches a customer, and the latency benefit of
INT4 over INT8 may not be worth a measurable drop in reasoning accuracy. Many people land on INT8
as the balance point.

Scenario B has no latency requirement and a large volume, so throughput per unit of compute
dominates. INT4's speed advantage compounds across ten thousand documents, and the review step
catches errors. INT4 is often the right call.

**Same model, same measurements, opposite conclusions**, because the use case is different.

There is no "best variant" — there is a best variant *for a stated purpose*. This reasoning is
the capstone's decision memo in miniature, and the capstone is graded on exactly this: not which
option you chose, but whether the choice follows from numbers you took.
</details>

## What good looks like

A weak justification:

> *INT4 is much faster and the quality is basically the same, so we should use it.*

A strong one:

> *Recommend INT8 for the chatbot. INT4 is 2.9× faster than FP16 versus INT8's 1.8×, but INT4 lost
> 3 of 10 reasoning prompts against INT8's 1, and this product answers questions where a wrong
> calculation is user-visible. INT8's 1.8× speedup already brings TPOT to 52 ms, which is below
> our 80 ms streaming target, so the extra speed buys nothing we need.*

The second one cites specific measurements, connects them to a stated requirement, and explains
why the discarded option was discarded. That is the standard.

## Key takeaways

- You measured both what quantization **gained** and what it **cost** — most people only measure
  the gain
- **Perplexity catches catastrophes; task evaluation informs decisions**
- Quality loss is uneven: reasoning degrades before instruction-following, which degrades before
  fluency
- **Fluent output is not evidence of preserved capability**
- Real file sizes exceed theoretical ones, and you have seen by how much
- The right variant depends on the use case — two engineers can choose differently and both be
  right, if both measured

## What's next

You now have five variants and a pile of numbers gathered slightly differently each time — some
with warmup, some at different prompt lengths, some on a busy machine.

Module 5 turns that into a benchmark you would be willing to defend in front of someone who
disagrees with your conclusion, and teaches you to read one to find what is actually limiting you.


---

# Module 4 Quiz — Quantization

**8 questions · ~25 minutes · Open notes**

---

## Question 1 — Calculation

A machine has **80 GB/s** of memory bandwidth. A model has **3 billion parameters**.

Compute the decode ceiling in tokens/sec for FP16, INT8, and INT4.

---

## Question 2 — Prediction with reasoning

A team runs a **reranking service**: 1,500-token documents in, a single relevance score out. They
quantize from FP16 to INT4 and measure almost no speedup.

**a)** Explain why.
**b)** Did they do something wrong?
**c)** What would actually help this service?

---

## Question 3 — Calculation

A 7B model on a **24 GB GPU**. KV cache is 128 KB per token. You want 4,096-token contexts.

Compute, for FP16 / INT8 / INT4:

**a)** Weight memory
**b)** Remaining VRAM for cache, assuming 2 GB reserved for activations
**c)** How many concurrent 4,096-token conversations each supports

---

## Question 4 — Multiple choice

A colleague reports that quantizing to INT4 made their model **4.1× faster** than the FP16
baseline.

What should you suspect?

- **A.** They used an unusually effective quantization method
- **B.** Their FP16 baseline was measured without a warmup run
- **C.** Their model has grouped-query attention
- **D.** Nothing — 4× is the expected result for INT4

---

## Question 5 — Diagnosis

A company deployed a quantized model for their customer support assistant. It scored well in
testing. Three weeks after launch, support agents report the assistant has become noticeably worse
at handling queries about their product's technical specifications, though it still writes
fluently.

The team quantized using a general-purpose text corpus for calibration.

**a)** What is the most likely cause?
**b)** Why did testing not catch it?
**c)** What would you change?

---

## Question 6 — Interpretation

An evaluation across three variants:

| Variant | Factual /10 | Instruction /10 | Reasoning /10 | Speed vs FP16 |
|---|---|---|---|---|
| FP16 | 9 | 9 | 8 | 1.0× |
| INT8 | 9 | 9 | 7 | 1.8× |
| INT4 | 9 | 7 | 4 | 3.1× |

Decide which variant to deploy for each, with one sentence of justification:

**a)** A customer-facing assistant that answers questions about pricing and quantities
**b)** An offline pipeline generating first-draft summaries, reviewed by humans before publication
**c)** An autocomplete feature suggesting the next few words as a user types

---

## Question 7 — Short answer

Your colleague says: *"I quantized the model and read through twenty outputs. They all look great.
Ship it."*

Explain why this is insufficient evidence, in two sentences.

---

## Question 8 — Multiple choice

Which is the strongest reason **not** to rely on perplexity alone when deciding whether to ship a
quantized model?

- **A.** Perplexity is expensive to compute
- **B.** Perplexity measures language modelling on a text sample, not whether the model can perform
  your task
- **C.** Perplexity is only defined for FP16 models
- **D.** Perplexity does not account for inference speed

---
---

# Answer Key

## Question 1

```
FP16:  3e9 × 2   = 6.0 GB    →  80e9 ÷ 6.0e9  ≈ 13.3 tokens/sec
INT8:  3e9 × 1   = 3.0 GB    →  80e9 ÷ 3.0e9  ≈ 26.7 tokens/sec
INT4:  3e9 × 0.5 = 1.5 GB    →  80e9 ÷ 1.5e9  ≈ 53.3 tokens/sec
```

Credit for noting these are **ceilings** — real measurements land below them, and INT4 in practice
delivers 2.5–3.5× rather than the theoretical 4×.

*Tests: LO1 — the formula, applied to unfamiliar numbers.*

## Question 2

**a)** The workload is **prefill-dominated** — 1,500 tokens in, effectively one out. Prefill is
compute-bound, not memory-bandwidth-bound. Quantization's speedup mechanism is reading fewer bytes,
which addresses a bottleneck this workload does not have.

**b) No.** The technique works exactly as documented. They applied it to a workload whose dominant
phase it does not accelerate. The mistake was not diagnosing the bottleneck first.

**c)** Faster compute — a GPU, or a better-optimized engine. **ONNX Runtime is a strong candidate
here** (module 2, lesson 2.4): prefill-heavy classification and reranking on CPU is its best case.
Batching would also help, since throughput rather than single-request latency is likely what
matters for a reranking service.

Quantization is still worth keeping for the memory saving and better batching — just not for the
speedup they expected.

*Tests: LO1 and module 5's diagnostic discipline — the most valuable question in the module.*

## Question 3

**a) Weights**
```
FP16:  14.0 GB      INT8:  7.0 GB      INT4:  3.5 GB
```

**b) Remaining for cache** (24 GB − weights − 2 GB activations)
```
FP16:  24 − 14 − 2 =  8.0 GB
INT8:  24 −  7 − 2 = 15.0 GB
INT4:  24 − 3.5 − 2 = 18.5 GB
```

**c) Concurrent 4,096-token conversations** (each needs `4,096 × 128 KB ≈ 524 MB`)
```
FP16:   8.0e9 ÷ 524e6 ≈ 15 conversations
INT8:  15.0e9 ÷ 524e6 ≈ 28 conversations
INT4:  18.5e9 ÷ 524e6 ≈ 35 conversations
```

**The point:** INT4 is 4× smaller than FP16 in weights but supports only **2.3×** the concurrency,
because activations and cache do not shrink. Full marks for observing that the concurrency gain is
sublinear in the weight reduction.

*Tests: LO1 — quantization's memory benefit, quantified realistically.*

## Question 4 — **B. The FP16 baseline was measured without a warmup**

4.1× **exceeds the theoretical maximum**. INT4 is 4× smaller, so 4× is the absolute ceiling — and
real implementations land at 2.5–3.5× because of metadata, higher-precision layers, and
dequantization cost.

Measuring above the ceiling means the baseline was inflated. A missing warmup on the FP16 run is the
most common cause: the baseline absorbed model-loading and cache-warming costs that the INT4 run
did not.

- **A** cannot break a physical bound
- **C** affects KV cache size, not weight bytes
- **D** is the misconception the question targets

*Tests: LO1 and LO3 — recognizing an impossible result. Deliberately unachievable.*

## Question 5

**a) A calibration mismatch.** The calibration corpus was general-purpose text, but production
traffic is technical product queries. Those produce different activation distributions, so the scale
factors were fitted to ranges the real traffic does not produce. Precision is being spent in the
wrong places.

**b) Testing used the same distribution as calibration.** If the test prompts were also
general-purpose, they exercised exactly the distribution the model was tuned for. **An evaluation
set that does not match production cannot detect a mismatch with production.**

Note also that the symptom is subtle: it still writes fluently. Fluency survives long after
capability degrades, so nothing looked broken.

**c)** Two changes:

1. **Re-calibrate on a few hundred real production queries** and re-quantize
2. **Rebuild the evaluation set from real traffic**, so the next quantization decision is made with
   evidence that can actually detect a problem

*Tests: LO2 — the failure mode with no error message.*

## Question 6

**a) FP16, or INT8 at a push.** Pricing and quantities are arithmetic. INT4's reasoning score of
4/10 is disqualifying — the assistant would give customers wrong numbers. INT8 loses one reasoning
point for a 1.8× speedup, which is defensible if latency matters; INT4 is not.

**b) INT4.** No latency pressure, high volume so the 3.1× compounds, and human review catches
errors. The reasoning drop is acceptable because the failure mode is caught downstream.

**c) INT4.** Autocomplete needs speed above all — a slow suggestion is a useless suggestion. The
task is essentially next-token fluency, where INT4 holds up (factual 9/10 unchanged); it does not
require multi-step reasoning at all.

**Three scenarios, three different answers, from one table.** Full marks require the justification
tying the choice to the specific requirement.

*Tests: LO3 — the core judgment this module builds.*

## Question 7

Model answer:

> *Reading outputs tests fluency, and fluency is the last thing quantization damages — reasoning and
> instruction-following degrade well before the text stops reading naturally. Twenty unscored
> outputs with no expected answers cannot detect a model that is confidently getting more things
> wrong, which is exactly what a quantization regression looks like.*

Full marks require both: the fluency point, and the absence of ground truth to score against.

*Tests: LO3 — the module's central discipline.*

## Question 8 — **B. Perplexity measures language modelling, not your task**

A model can hold perplexity nearly constant while losing the ability to follow a format or complete
a chain of arithmetic. Perplexity is a useful smoke test for catching catastrophic damage quickly;
it cannot support a shipping decision.

- **A** is false — it is cheap
- **C** is false
- **D** is true but irrelevant; nobody expects a quality metric to measure speed

*Tests: LO3 — knowing the limits of the cheap metric.*


---

# Lesson 5.1 — What Makes a Benchmark Trustworthy

**Module 5: Benchmarking and Performance Tuning** · 12 minutes · CPU

---

## Introduction

You have five variants of a model and a results file assembled slightly differently each time.
Some runs had a warmup, some may not have. Some were taken while a browser was open. The prompt
lengths varied.

That is normal for learning. It is not good enough to make a recommendation with, and starting in
module 7 you will be spending money based on these numbers.

This module fixes the measurement, then teaches you to read it. Here is the standard everything
follows from:

> A benchmark is trustworthy when **someone who distrusts your conclusion can reproduce it and get
> the same answer.**

That is a higher bar than "I measured it." It means your method has to be visible, your conditions
have to be stated, and your numbers have to be stable enough that a repeat run agrees.

## The five requirements

### 1. Warm up, and discard the warmup

The first run pays for lazy loading, cold file caches, memory allocation, and any just-in-time
compilation. Including it in your measurement makes every subsequent optimization look better than
it is — because your **baseline** absorbed the startup cost and your optimized version did not.

You have been doing this since module 1. From here it is a rule, not a suggestion.

### 2. Repeat, and report the variance

One run measures one run.

Report the median and the spread. If your three runs vary by 20%, **that variance is a finding**.
It usually means something is interfering — thermal throttling, background load, or a genuinely
noisy system — and it needs to be understood before the numbers mean anything.

Reporting only the best of several runs is the most common form of accidental dishonesty in
performance work. It is not usually deliberate; people simply re-run until they get a number they
like, and stop.

### 3. State the workload

"It does 40 tokens per second" is meaningless.

Forty tokens per second at what prompt length? What output length? What concurrency? What
precision? Module 1 established that request shape changes everything, so a throughput number
without its shape cannot be compared to anything — including your own earlier measurement.

### 4. Control the conditions

Same machine. No background load. Plugged in. And think about thermal state: laptops throttle, and
a benchmark that runs for ten minutes may be measuring your cooling system rather than your model.

If your last configuration in a sweep is consistently slower than the first, suspect heat before
you suspect the configuration.

### 5. Report percentiles

From module 1, lesson 1.3. Now non-negotiable: p50, p90, p99. Never a bare mean.

## The requirement specific to this domain

There is a sixth, and it is the one people miss.

**Your workload shape must match what you will actually deploy.**

A summarization workload (2,000 tokens in, 100 out) and a chat workload (30 in, 500 out) stress
opposite parts of the system. Benchmarking one and deploying the other produces a capacity plan
that is confidently wrong — you will have optimized prefill and shipped a decode-bound service, or
the reverse.

The practical approach, and what this module's lab does: **fix at least two shapes and hold them
constant across every comparison.** One prefill-heavy, one decode-heavy. Then you can see not just
which variant is fastest, but whether the ranking changes between shapes — which, as you will
discover in lesson 5.4, it does.

## Anti-patterns you will encounter

You will see all of these in vendor material. Recognizing them is part of the skill.

- **Best-of-N reported as the result.** Run it ten times, publish the fastest
- **Benchmarking at concurrency 1 and extrapolating to production.** Single-request performance
  says almost nothing about behaviour under load, as module 3 demonstrated
- **Comparing across different hardware, precisions, or prompt lengths without saying so**
- **Reporting a mean latency with no tail**
- **Measuring a warm model against a cold competitor.** Subtle, common, and completely invalidating

## Two reports of the same experiment

Here is what you would have written in module 2:

> *"ONNX is 1.8× faster."*

Here is a proper report of the identical experiment:

```
Model      Qwen2.5-1.5B-Instruct
Hardware   Intel i7-1260P, 4 P-cores + 8 E-cores, 32 GB DDR5-4800
Workload   prompt 512 tokens, output 128 tokens, concurrency 1
Method     3 warmup runs discarded, 10 measured runs, greedy decoding

Variant              TTFT p50   TPOT p50   tok/s median   tok/s range
PyTorch FP16           1.84 s     0.094 s        10.6      10.1 – 10.9
ONNX FP16 (tuned)      1.21 s     0.052 s        19.2      18.7 – 19.6
```

What does the second report let a reader do that the first does not?

- **Check whether the comparison was fair** — same workload, same method, both stated
- **Judge whether the difference exceeds the noise** — the ranges do not overlap, so yes
- **Reproduce it** — everything needed is on the page
- **Apply it to their own situation** — they can see this is a decode-heavy result at concurrency
  1, and reason about whether it transfers to their workload

The first report is a **claim**. The second is **evidence**.

## Practice

### 1. Critique these claims

What is missing or misleading in each?

1. *"Our engine achieves 3,000 tokens/sec."*
2. *"INT4 was 4.2× faster in our test."*
3. *"Average latency is 800 ms."*
4. *"We ran each configuration once and picked the winner."*

<details>
<summary>Answers</summary>

**1.** No concurrency, no shape, no hardware, no precision. Almost certainly *aggregate* throughput
at high concurrency, quoted in a way that invites you to read it as single-request speed. Those
differ by more than an order of magnitude.

**2.** Faster at what? Almost certainly a decode-heavy shape, which is quantization's best case.
Also worth noting: 4.2× is *above* the theoretical ceiling from module 4, which suggests the FP16
baseline was measured without a warmup — that is exactly how you manufacture an impossible
speedup.

**3.** No tail. An 800 ms mean is compatible with a p99 of 12 seconds. Module 1's ten-latency
example had a mean that described no request that happened.

**4.** No repetition, no variance. With run-to-run noise of 10–20%, a single run cannot distinguish
two configurations that differ by less than that. The "winner" may be noise.
</details>

### 2. Specify a benchmark

**Scenario:** an internal chat assistant. About 40 concurrent users during office hours. Short
prompts, long answers. The team wants to know whether their current hardware is sufficient and
whether quantization would help.

Specify the benchmark: workload shapes, concurrency levels, metrics, run counts.

<details>
<summary>Model answer</summary>

**Workload shape.** Primary: 50-token prompt, 400-token output — matches "short prompts, long
answers." Secondary: 500-token prompt, 200-token output, to represent conversations that have
accumulated history. Two shapes, because the second is what happens after ten turns.

**Concurrency levels.** 1, 10, 25, 40, 60. Include 1 for a per-request baseline, 40 because that is
the stated load, and 60 to see what happens if usage grows — you want to know where the knee is
relative to your requirement, not just whether you clear it today.

**Variants.** FP16 and INT8 at minimum, since the question explicitly asks about quantization.
Include INT4 if quality evaluation supports it.

**Metrics.** TTFT p50/p90/p99, TPOT p50/p90/p99, aggregate throughput, queue depth, and KV cache
utilization at each concurrency level.

**Runs.** Enough requests per level to make p99 meaningful — several hundred, not twenty. Three
warmup requests discarded at each level.

**Conditions to record.** Hardware, precision, engine version, and whether anything else was
running.
</details>

## Key takeaways

- A benchmark is trustworthy if **a skeptic can reproduce it**
- Warm up and discard; repeat and report variance; state the workload and the conditions
- Report **percentiles**, never a bare mean
- **Workload shape must match deployment** — pick shapes deliberately and hold them fixed across
  comparisons
- A number without its conditions is a claim, not evidence
- Best-of-N, concurrency-1 extrapolation, and unstated conditions are the anti-patterns to
  recognize

## What's next

Everything so far measures one request at a time. Servers are judged under load — and load reveals
a shape that no single-request measurement can show you.


---

# Lesson 5.2 — Load and the Saturation Curve

**Module 5: Benchmarking and Performance Tuning** · 11 minutes · CPU

---

## Introduction

You have already drawn this curve. In module 3's lab you swept concurrency, plotted throughput and
latency together, and marked the point where one flattened and the other turned upward.

This lesson names the parts, explains the mechanism, and adds the one check that stops you
misreading it entirely.

## Generating load

A load generator issues requests at **controlled concurrency** — holding N requests in flight at
all times — rather than firing as fast as it can.

### Closed-loop versus open-loop

**Closed-loop** holds N requests in flight. When one returns, it sends another. It cannot overload
the server, because it self-throttles: if the server slows down, the client naturally sends less.

**Open-loop** sends at a fixed rate regardless of what the server is doing. It *can* overload the
server, which is how you discover what overload looks like.

They measure different things. Closed-loop measures **capacity** — how much work the system can
sustain. Open-loop measures **behaviour past capacity** — what happens when demand exceeds what
you can serve.

This course uses closed-loop, because we want to find the operating point. Know the distinction
exists, because a closed-loop benchmark will never show you a queue growing without bound, and
that is a real production failure mode.

### The check people skip

> **⚠️ Your client can be the bottleneck**
>
> A single-threaded Python client, doing tokenization and JSON parsing between requests, can become
> the limit before the server does.
>
> The resulting curve looks **exactly** like server saturation: throughput plateaus, and adding
> concurrency does not help.
>
> **The distinguishing check:** if throughput plateaus while the server reports low utilization and
> a queue depth of zero, the server is not the problem. It never received more work.

This is the single most common way a load test lies to you, and it is easy to check because you
already know how to read the server's metrics from module 3.

## The saturation curve

Sweep concurrency, plot throughput and latency together. Three regions:

**Underloaded.** Throughput rises nearly linearly with concurrency. Latency barely moves. The
machine has spare capacity, and each additional request gets served without displacing anyone.

**The knee.** Throughput growth flattens. Latency begins climbing. This is capacity.

**Saturated.** Throughput is flat, or falling. Latency rises steeply — roughly linearly with
concurrency — because requests spend an increasing fraction of their life waiting rather than
being served. Adding load past this point buys nothing and costs every user.

> **The operational rule: run at or slightly below the knee.**
>
> Past it, you are paying in latency for throughput you are not receiving.

**Why latency rises past the knee**, mechanically: the server can only work on so many sequences at
once. Beyond that, arriving requests queue. Queueing time adds to end-to-end latency but adds
nothing to throughput — the machine was already busy. **Queue depth**, which you watched in module
3, is the direct evidence.

## A worked curve

Measured on the reference machine, vLLM serving Qwen2.5-1.5B, chat-shaped workload:

| Concurrency | Throughput (tok/s) | p50 (s) | p99 (s) | Queue depth |
|---|---|---|---|---|
| 1 | 19 | 6.7 | 6.9 | 0 |
| 5 | 78 | 8.1 | 9.4 | 0 |
| 10 | 121 | 10.6 | 14.2 | 1 |
| 25 | 148 | 21.4 | 38.1 | 9 |
| 50 | 152 | 42.8 | 79.5 | 28 |

Read it carefully.

**Concurrency 1 → 5.** Throughput quadruples, 19 to 78. Latency rises 21%. Excellent trade — this
is the underloaded region, and you should absolutely be running here rather than at concurrency 1.

**Concurrency 5 → 10.** Throughput rises 55%. Latency rises 31%. Still a good trade.

**Concurrency 10 → 25.** Throughput gains 22% — 121 to 148. p50 latency **doubles**. p99 nearly
**triples**, 14.2 to 38.1 seconds. This is a bad trade for anything interactive and an acceptable
one for a batch job.

**Concurrency 25 → 50.** Throughput gains 2.7%. Latency doubles again. This is pure loss.

**The knee sits around concurrency 10–15.**

Notice the cleanest single indicator: **queue depth leaves zero between concurrency 5 and 10.**
That transition is the knee announcing itself. Throughput and latency curves require
interpretation; queue depth becoming non-zero is a fact.

## Practice

### 1. Find the knee

| Concurrency | Throughput (tok/s) | p99 (s) |
|---|---|---|
| 1 | 42 | 3.1 |
| 4 | 158 | 3.4 |
| 8 | 291 | 4.0 |
| 16 | 380 | 7.2 |
| 32 | 402 | 15.8 |
| 64 | 405 | 32.4 |

Where is the knee? Justify it in one sentence.

<details>
<summary>Answer</summary>

**Between 16 and 32.**

From 8 to 16, throughput rises 31% for an 80% latency increase — still arguably worthwhile. From
16 to 32, throughput rises 5.8% while p99 latency more than doubles. From 32 to 64, throughput
rises 0.7% while latency doubles again — pure waste.

The knee is around **concurrency 16–24**, and running above 32 is strictly worse for everyone.
</details>

### 2. Choose an operating point

Same table. Two different requirements:

**a)** p99 must stay under 15 seconds.
**b)** Maximize throughput; latency is irrelevant.

<details>
<summary>Answers</summary>

**a) Concurrency 32.** It delivers 402 tok/s at a p99 of 15.8 s — which slightly exceeds the
requirement, so realistically you would run at concurrency 24 or so and measure, or run at 16 (7.2
s p99, 380 tok/s) for comfortable margin. Note you give up only 5% of throughput for a 2× latency
improvement.

**b) Concurrency 64,** technically — but it delivers 0.7% more throughput than 32 while doubling
latency, so even for a batch job there is no reason to go there. **32 is the sensible answer even
when latency does not matter**, because you gain essentially nothing past it.

The lesson: **the curve does not choose for you. The requirement does.** And sometimes the
requirement points at the same place regardless.
</details>

### 3. Diagnose a suspicious curve

Throughput plateaus at concurrency 8 and never rises again, no matter how much concurrency you
add. The server reports **queue depth 0** and **low utilization** throughout.

<details>
<summary>Answer</summary>

**The client is the bottleneck, not the server.**

Queue depth zero means the server always had capacity to spare — nothing was ever waiting. Low
utilization confirms it was not working hard. The server is not receiving more than 8 concurrent
requests regardless of what your load generator thinks it is sending.

Likely causes: a single-threaded client, a connection pool capped at 8, or client-side work
(tokenization, JSON serialization) serializing the requests.

**Fix:** more client workers or multiple client processes, then re-run the sweep. Until then, the
curve tells you about your client and nothing about your server.
</details>

## Key takeaways

- Load generators hold requests in flight; **closed-loop self-throttles, open-loop can overload**
- The saturation curve has three regions: **underloaded, knee, saturated**
- The **knee is your capacity** — run at or slightly below it
- **Queue depth leaving zero** is the clearest single indicator of the knee
- Past the knee, extra load buys latency for everyone and throughput for no one
- **Verify the client is not the bottleneck** before believing any plateau

## What's next

You can now see *that* you are limited, and at what load. The next question is the one that tells
you what to do about it: limited **by what**?


---

# Lesson 5.3 — Finding the Bottleneck

**Module 5: Benchmarking and Performance Tuning** · 10 minutes · CPU

---

## Introduction

Your deployment is slower than you want. You have four techniques available and a limited amount
of time.

Applying the wrong one is not neutral — it is a day of work for no measurable result, and it
happens constantly. Someone spends a week tuning thread counts on a workload that was limited by
memory bandwidth, and ends up with a 3% improvement and a theory about why the technique is
overrated.

This lesson is the diagnostic procedure that prevents that.

## The four candidates

| Bottleneck | Symptoms | Confirm by | Fix |
|---|---|---|---|
| **Memory bandwidth** | Decode slow, TPOT high; throughput near the calculated ceiling; extra cores change nothing | Compare measured tok/s against `bandwidth ÷ weight bytes` | Quantize (module 4); smaller model; higher-bandwidth hardware |
| **Compute** | Prefill slow, TTFT high on long prompts; processor fully utilized; scales with core count | Watch utilization during prefill; vary prompt length | Faster processor or GPU; better kernels; shorter prompts |
| **Memory capacity** | Low concurrency ceiling; KV cache at 100%; requests queue while compute idles; OOM at higher batch | Watch KV cache utilization and queue depth together | Quantize; lower max model length; lower max sequences; more VRAM |
| **Network / client** | Throughput plateaus with server idle and queue depth zero; unexplained gaps in latency | Compare client-measured against server-measured latency | More client concurrency; multiple client processes; check payload size and locality |

## The reasoning behind the table

Do not memorize it. Understand why each bottleneck lands where it does, and you can reconstruct
it.

**Each bottleneck has a signature in *which* metric is bad:**

- **TPOT is bad → memory bandwidth.** TPOT measures decode, decode reads all the weights per
  token, so a bad TPOT points at how fast bytes move
- **TTFT is bad → compute.** TTFT measures prefill, prefill is arithmetic-heavy, so a bad TTFT
  points at how fast arithmetic happens
- **Queue depth is deep while compute is idle → memory capacity.** The scheduler wants to admit
  more sequences and cannot find cache blocks for them. Nothing is compute-limited; the memory ran
  out
- **Client and server disagree about latency → network or client.** The server thinks it answered
  in 200 ms; the client measured 900 ms. The missing 700 ms happened outside the server

This is why module 1 insisted on measuring TTFT and TPOT separately rather than reporting one
latency figure. **A combined number cannot distinguish a bandwidth problem from a compute problem,
and those need opposite fixes.** That insistence pays off here.

## The levers, ranked

You now have all four techniques from Part One:

1. **Quantization** (module 4) — usually the largest single win for decode, and it frees memory as
   a side effect. Often fixes two bottlenecks at once
2. **Batching configuration** (module 3) — large throughput gains at concurrency, at the cost of
   per-request latency
3. **Engine choice** (modules 2 and 3) — matching engine to workload can be a step change in
   either direction
4. **Session and thread tuning** (module 2) — real, but usually tens of percent rather than
   multiples

> **The ordering rule**
>
> **Measure first. Then apply the lever that matches the bottleneck you found.**
>
> Applying lever 4 to a memory-bandwidth problem is the most common waste of time in this field.

## Three diagnostic cases

### Case 1

Serving a 7B model in FP16 on a 16 GB GPU. Throughput plateaus at concurrency 4. KV cache
utilization 100%, GPU compute utilization 35%, queue depth 12.

<details>
<summary>Diagnosis and fix</summary>

**Memory capacity.**

The weights consume 14 of 16 GB, leaving under 2 GB for KV cache. The scheduler cannot admit more
than about four sequences because there are no blocks to give them. Compute is idle at 35% —
the GPU is not the constraint. Queue depth of 12 confirms demand exists.

**Fix:** quantize to INT8 (7 GB of weights) or INT4 (3.5 GB), freeing 7–10 GB for cache.

**Expected effect:** a large concurrency increase — potentially 4× to 6× more concurrent
sequences — plus a modest per-request speedup from the bandwidth reduction. This is the case where
quantization fixes the thing you did not quantize for.
</details>

### Case 2

A CPU deployment. TPOT is 95 ms. Measured throughput 10.5 tok/s. Calculated bandwidth ceiling 16
tok/s. All cores at 40% utilization.

<details>
<summary>Diagnosis and fix</summary>

**Memory bandwidth — and it is performing normally.**

10.5 ÷ 16 = **66% of the theoretical ceiling.** That is squarely in the healthy range from module
1. Cores at 40% is exactly what memory-bound work looks like: the processor is waiting, not
working.

**Fix:** quantization is the only meaningful lever. More cores will not help — they would also be
waiting.

**The correct action may be to stop.** This system is performing as physics allows. If 10.5 tok/s
is not enough, the honest answer is quantize or get faster memory, not "tune harder."
</details>

### Case 3

A GPU deployment behind a load generator. Throughput flat at 140 tok/s from concurrency 8 upward.
Server reports queue depth 0, GPU utilization 45%.

<details>
<summary>Diagnosis and fix</summary>

**The client.**

Queue depth zero and 45% GPU utilization at every concurrency level means the server always had
spare capacity. It never received more than 8 concurrent requests.

**Fix:** more client workers, or multiple client processes. Then re-run the sweep.

Until that is done, this benchmark tells you about your load generator and nothing about your
server.
</details>

> **Case 2 is the one to remember.**
>
> Sometimes the correct diagnosis is **"nothing is wrong."** Recognizing a healthy system and
> stopping is a skill, and it is rarer than it should be. The alternative is spending a week
> tuning something that was already at 66% of its physical limit.

## Practice

Diagnose each and prescribe one change.

**1.** TTFT rises sharply with prompt length. TPOT is flat and near the calculated ceiling. All
cores pinned at 100% during the first second of each request, then dropping.

**2.** A deployment serves 30 concurrent users comfortably. At 35 it starts returning errors. KV
cache utilization was at 94% at 30 users.

**3.** Measured throughput is 14 tok/s against a calculated ceiling of 16 tok/s. Latency is stable.
Queue depth is 0. The team wants it faster.

**4.** p99 latency is 4× p50. Throughput is well below the knee. Queue depth is 0 most of the time
but occasionally spikes to 15.

<details>
<summary>Answers</summary>

**1. Compute-bound prefill.** TTFT scaling with prompt length plus full utilization during the
prefill window is the signature. TPOT near ceiling means decode is fine. Fix: a faster processor
or a GPU, or shorten prompts. Note this workload would gain little from quantization — module 4,
lesson 4.1.

**2. Memory capacity.** 94% cache utilization at 30 users means 35 exhausts it, and the errors are
rejections. Fix: reduce max model length, reduce max sequences to fail gracefully rather than
erroring, or quantize to free cache. Quantizing is the fix that increases capacity rather than
just managing the shortage.

**3. Nothing is wrong.** 14 ÷ 16 = 87.5% of ceiling — excellent. This system is close to its
physical limit. The only real lever is quantization or faster memory. The correct response is to
set expectations rather than tune.

**4. Two plausible causes, and one measurement distinguishes them.** Intermittent queueing (the
spikes to 15) would explain a bad tail — but so would bursty client behaviour or occasional
unusually long requests. **The distinguishing measurement:** correlate the slow requests with the
queue depth spikes. If the p99 requests are the ones that arrived during a spike, it is queueing
and you need more capacity or smoother admission. If they are not, look at whether those specific
requests had unusual shapes.
</details>

## Key takeaways

- Four bottlenecks — **memory bandwidth, compute, memory capacity, client/network** — each with a
  distinct metric signature
- **TPOT** points at bandwidth; **TTFT** points at compute; **queue depth with idle compute**
  points at capacity; a **client/server latency gap** points at the client
- Levers ranked: quantization, batching configuration, engine choice, session tuning
- **Match the lever to the measured bottleneck.** Never optimize before diagnosing
- Quantization often fixes two bottlenecks at once — bandwidth and capacity
- **Recognizing a healthy system is a skill.** Sometimes the answer is that nothing is wrong

## What's next

Every technique from Part One is now in hand, along with a procedure for choosing between them.
Measure them all properly, in one table, and produce the artifact that Part Two deploys and the
capstone argues from.


---

# Lesson 5.4 — Lab: The Comparison Table

**Module 5: Benchmarking and Performance Tuning** · 12 minutes · CPU

---

## Introduction

You are building the benchmark harness you will use for the rest of the course — including against
paid endpoints in module 7 and a production deployment in module 8.

Its output is a capstone deliverable. Build it properly.

## The harness

The design requirement that matters: **the same code must measure a local model and a remote HTTP
endpoint.** Module 8 compares a laptop against a cloud deployment directly, and that comparison is
only valid if both numbers came from identical measurement code.

```python
"""Reusable inference benchmark. Works against local models and HTTP endpoints."""

import argparse
import json
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, asdict


@dataclass
class Conditions:
    """Recorded alongside every result. A number without these is unusable."""
    target: str
    hardware: str
    prompt_tokens: int
    output_tokens: int
    concurrency: int
    warmup_runs: int
    measured_runs: int


def percentile(values, p):
    ordered = sorted(values)
    index = min(int(len(ordered) * p / 100), len(ordered) - 1)
    return ordered[index]


def benchmark(client, conditions: Conditions) -> dict:
    """Run warmup, then measured requests, and summarise."""
    prompt = "the " * conditions.prompt_tokens

    for _ in range(conditions.warmup_runs):
        client.generate(prompt, conditions.output_tokens)

    results = []

    def one_request():
        start = time.perf_counter()
        ttft, tokens = client.generate(prompt, conditions.output_tokens)
        total = time.perf_counter() - start
        return {
            "ttft": ttft,
            "tpot": (total - ttft) / max(tokens - 1, 1),   # tokens AFTER the first
            "total": total,
            "tokens": tokens,
        }

    wall_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=conditions.concurrency) as pool:
        futures = [pool.submit(one_request)
                   for _ in range(conditions.measured_runs)]
        results = [f.result() for f in futures]
    wall_total = time.perf_counter() - wall_start

    latencies = [r["total"] for r in results]
    total_tokens = sum(r["tokens"] for r in results)

    return {
        "conditions": asdict(conditions),
        "ttft_p50": percentile([r["ttft"] for r in results], 50),
        "ttft_p99": percentile([r["ttft"] for r in results], 99),
        "tpot_p50": percentile([r["tpot"] for r in results], 50),
        "p50": percentile(latencies, 50),
        "p90": percentile(latencies, 90),
        "p99": percentile(latencies, 99),
        "throughput": total_tokens / wall_total,      # aggregate, all requests
        "spread": max(latencies) - min(latencies),
    }


def as_markdown_row(result: dict, label: str) -> str:
    c = result["conditions"]
    return (f"| {label} | {c['hardware']} | {c['prompt_tokens']} | "
            f"{c['output_tokens']} | {c['concurrency']} | "
            f"{result['ttft_p50']:.2f} | {result['tpot_p50']:.4f} | "
            f"{result['throughput']:.1f} | {result['p99']:.2f} |")
```

Two design decisions worth noticing:

**Conditions are a required argument, not an optional annotation.** You cannot produce a number
without recording what produced it. The harness makes the right thing the easy thing.

**Throughput is aggregate across all requests over wall-clock time.** That is the operator's
metric from module 1. State this convention when you report, because the alternative — per-request
token rate — is a different number.

Two client adapters, sharing the same interface:

```python
class LocalClient:
    """Wraps a local model."""
    def generate(self, prompt, max_tokens) -> tuple[float, int]:
        ...   # returns (ttft_seconds, tokens_generated)


class HTTPClient:
    """Wraps any OpenAI-compatible endpoint — vLLM, HF, RunPod, SageMaker."""
    def __init__(self, base_url, api_key="not-needed"):
        ...
    def generate(self, prompt, max_tokens) -> tuple[float, int]:
        ...   # streams, times the first chunk
```

The `HTTPClient` is what makes modules 7 and 8 possible. Because vLLM speaks the OpenAI protocol
(module 3), one adapter covers every remote deployment in the rest of the course.

## Exercise 1 — Two shapes, all variants

Run the harness across every variant you have built:

- PyTorch FP16
- ONNX FP16 (tuned)
- vLLM (Docker CPU, float32 — see the note below)
- INT8 GGUF
- INT4 GGUF

Under both shapes:

- **Summarization:** 2,000-token prompt, 100-token output
- **Chat:** 30-token prompt, 500-token output

Ten cells. Produce one table.

> **⚠️ Label the vLLM row carefully.** The module 3 CPU container runs `--dtype float32`, because CPU
> FP16 support is limited. That row is **not** directly comparable to your FP16 PyTorch baseline —
> it is a different precision. Note it in the table rather than quietly ranking them against each
> other, which is exactly the unstated-conditions error lesson 5.1 warns about.
>
> Your Colab T4 numbers from module 3 are FP16 and comparable, but on different hardware. Keep the
> hardware column populated.

> **What you are looking for**
>
> **The ranking is not the same between the two shapes.**
>
> Quantization's advantage is much larger on the chat shape, because chat is decode-dominated and
> quantization is a bandwidth fix (module 4, lesson 4.1). On the summarization shape — mostly
> prefill, which is compute-bound — the variants cluster much more closely together.
>
> **A student who reports one ranking has missed the point of the exercise.** State which variant
> wins each shape, and explain the difference.

> **Runtime warning:** the 2,000-token prompt cells are slow on CPU. Budget time, or run the
> summarization shape for three variants rather than five — the interesting finding lives in the
> chat column.

## Exercise 2 — Saturation curve

Take your best variant. Sweep concurrency at **1, 5, 10, 25, 50** against the vLLM server.

Plot throughput and p99 latency together on dual y-axes. **Mark the knee.** Record the concurrency
it sits at.

Compare this to the knee you found in module 3's lab. If quantization moved it, explain why.

<details>
<summary>What to expect</summary>

The knee usually moves **right** after quantization — smaller weights mean more memory free for KV
cache, which means the scheduler can admit more sequences before hitting the capacity wall. You
can sustain more concurrency before latency turns up.

That is module 3's lesson and module 4's lesson interacting, which is exactly the kind of thing a
comparison table makes visible and a single measurement does not.
</details>

## Exercise 3 — Diagnose your own machine

Using lesson 5.3's table and your own measurements, answer:

**Which resource limits your deployment?**

Cite the specific numbers that support it:

- Measured tokens/sec against your calculated ceiling
- Queue depth at your operating point
- KV cache utilization
- Core utilization during prefill and during decode

Then name **the one change you would make next**, and predict its effect in a sentence.

Being able to say "nothing is wrong, this is at 80% of its physical limit" is a valid and valuable
answer.

## Exercise 4 — Write it up

Produce a benchmark report with the full header from lesson 5.1:

```markdown
# Inference Benchmark Report

**Model:** Qwen2.5-1.5B-Instruct
**Hardware:** [processor], [n] physical cores, [x] GB [memory type]
**Memory bandwidth:** [y] GB/s (calculated FP16 ceiling: [z] tok/s)
**Method:** 3 warmup runs discarded, [n] measured runs, greedy decoding
**Date:** [date]

## Chat shape — 30-token prompt, 500-token output, concurrency 1

| Variant | TTFT p50 | TPOT p50 | tok/s | p99 | Spread |
|---------|----------|----------|-------|-----|--------|

## Summarization shape — 2,000-token prompt, 100-token output, concurrency 1

| Variant | TTFT p50 | TPOT p50 | tok/s | p99 | Spread |
|---------|----------|----------|-------|-----|--------|

## Saturation — best variant, chat shape

| Concurrency | Throughput | p50 | p99 | Queue depth |
|-------------|------------|-----|-----|-------------|

**Knee:** concurrency [n]

## Bottleneck diagnosis

[Which resource, the numbers supporting it, and the next change you would make]
```

Write it for **someone who was not present and is inclined to doubt you.** That is the standard
from lesson 5.1, and this report is where you meet it.

> **This report is a capstone deliverable** and the reference point for every remote deployment in
> modules 6, 7, and 8. Every cloud endpoint you measure gets compared against these rows.

## Key takeaways

- One harness, two workload shapes, every variant — **measured identically**
- The same code measures a local model and a remote endpoint, which is what makes module 8's
  comparison valid
- **The ranking changed between shapes**, and you can explain why
- You have a saturation curve with a marked knee for your own hardware
- You have a written bottleneck diagnosis supported by numbers
- Everything deployed in Part Two gets measured with this same harness

## What's next

Part One is complete. You know how inference works, you have made it substantially faster, and you
can prove every claim you would make about it.

It runs on your laptop and nowhere else. Part Two fixes that — starting with the container, and
starting to cost money.


---

# Module 5 Quiz — Benchmarking and Performance Tuning

**7 questions · ~25 minutes · Open notes**

---

## Question 1 — Critique

A vendor publishes:

> *"Our inference engine delivers 4,200 tokens/sec — 3.8× faster than the leading alternative.
> Average latency: 340 ms."*

List four things you would need to know before believing this comparison is fair.

---

## Question 2 — Interpretation

| Concurrency | Throughput (tok/s) | p50 (s) | p99 (s) | Queue depth |
|---|---|---|---|---|
| 1 | 31 | 4.2 | 4.4 | 0 |
| 4 | 118 | 4.6 | 5.1 | 0 |
| 8 | 205 | 5.4 | 6.8 | 0 |
| 16 | 268 | 8.9 | 13.1 | 2 |
| 32 | 291 | 17.2 | 29.4 | 11 |
| 64 | 294 | 34.8 | 61.7 | 34 |

**a)** Where is the knee? Justify it with two pieces of evidence.
**b)** Choose an operating point for a requirement of "p99 under 10 seconds."
**c)** Choose an operating point for "maximize throughput, latency irrelevant." Explain why your
answer might not be the highest concurrency in the table.

---

## Question 3 — Diagnosis

For each set of measurements, name the bottleneck and the one change you would make.

**a)** TPOT 88 ms. Measured 11.4 tok/s. Calculated ceiling 13 tok/s. All cores at 35%.

**b)** TTFT grows linearly with prompt length. TPOT flat. CPU pinned at 100% during the first
second of each request.

**c)** Throughput plateaus at concurrency 12 regardless of added load. Server reports queue depth 0
and GPU utilization 40%.

**d)** Deployment serves 25 concurrent users fine. At 30 it returns errors. KV cache was at 96% at
25 users.

---

## Question 4 — Multiple choice

You benchmark five model variants under a chat-shaped workload and rank them. Your colleague plans
to deploy the winner for a document summarization service.

What is the problem?

- **A.** Nothing — the fastest variant is the fastest variant
- **B.** Chat is decode-dominated and summarization is prefill-dominated, so the ranking may not
  transfer
- **C.** The benchmark should have used more concurrency
- **D.** Summarization requires a different model architecture

---

## Question 5 — Short answer

Your load test shows throughput plateauing at 140 tok/s. Before concluding you have found your
server's capacity, what is the one check you must perform, and what would confirm or rule out the
alternative explanation?

---

## Question 6 — Practical

You are asked to benchmark a new deployment. Write the header block you would put at the top of
your report — every field a skeptical reader needs.

---

## Question 7 — Judgment

A team has spent three weeks tuning thread counts, buffer allocation, and graph optimization
settings. They have improved throughput from 12.1 to 13.0 tokens/sec. Their calculated bandwidth
ceiling is 14 tokens/sec.

**a)** What should you tell them?
**b)** What should they have done first?
**c)** What is the only remaining lever with meaningful headroom?

---
---

# Answer Key

## Question 1

Any four of:

1. **Concurrency.** 4,200 tok/s is almost certainly aggregate throughput at high concurrency, not
   single-request speed. Quoted alongside a 340 ms latency figure, it invites the reader to conflate
   them
2. **Workload shape.** Prompt and output lengths. A prefill-heavy shape and a decode-heavy shape
   produce completely different numbers on the same hardware
3. **Hardware, for both systems.** Was the "leading alternative" run on the same machine?
4. **Precision.** Comparing a quantized engine against an FP16 alternative is not an engine
   comparison
5. **Method.** Warmup, run counts, and whether both systems were warm
6. **The latency tail.** "Average latency" hides the p99, and at the concurrency implied by 4,200
   tok/s the tail is likely bad
7. **Which engine version**, and whether the alternative was tuned at all

*Tests: LO1 — critical reading of a performance claim.*

## Question 2

**a) Between concurrency 8 and 16.**

Two pieces of evidence:

1. **Queue depth leaves zero** between 8 and 16 — the cleanest single indicator. Requests have begun
   waiting rather than being served immediately
2. **The throughput/latency trade turns bad.** From 8→16 throughput gains 31% while p99 nearly
   doubles. From 16→32 throughput gains 8.6% while p99 more than doubles again

**b) Concurrency 8** (p99 6.8 s, comfortably under 10 s) delivering 205 tok/s. Concurrency 16 gives
p99 13.1 s, which violates the requirement. You could test 10–12 to find the exact boundary, but 8
is the safe answer with margin.

**c) Concurrency 32, not 64.**

64 delivers 294 tok/s versus 32's 291 — a **1% gain** for double the latency. Even when latency is
"irrelevant," there is no reason to accept it for nothing. And a deeper queue means more memory
held by waiting requests and a longer drain if you need to stop.

Full marks require recognizing that the highest concurrency is not the throughput answer.

*Tests: LO2 — reading the curve and letting the requirement choose.*

## Question 3

**a) Memory bandwidth — and it is healthy.** 11.4 ÷ 13 = **88% of ceiling**, which is excellent.
Cores at 35% is the signature of waiting on memory, not compute. **The change: none.** Set
expectations. If more speed is genuinely required, quantization is the only meaningful lever.

**b) Compute-bound prefill.** TTFT scaling with prompt length plus full CPU utilization during the
prefill window. **The change:** faster processor or a GPU. Note this workload would gain little from
quantization.

**c) The client.** Queue depth 0 and 40% GPU utilization at every level means the server never
received more than 12 concurrent requests. **The change:** more client workers or multiple client
processes, then re-run the sweep.

**d) Memory capacity.** 96% cache utilization at 25 users means 30 exhausts it, and the errors are
rejections. **The change:** quantize to free VRAM for cache — this increases capacity rather than
rationing it. Reducing `max_model_len` or `max_num_seqs` would make it degrade gracefully but would
not serve more users.

*Tests: LO3 — including a healthy system, a client-side bottleneck, and a case where the fix is
"nothing."*

## Question 4 — **B. The ranking may not transfer**

Chat (short prompt, long output) is decode-dominated, so quantization and bandwidth optimizations
dominate the ranking. Summarization (long prompt, short output) is prefill-dominated, where those
advantages largely disappear and compute-side optimizations matter more.

The variants can and do reorder between the two shapes. Benchmarking one and deploying the other is
exactly the mistake lesson 5.1 warns about.

*Tests: LO1 — workload shape as a first-class benchmark parameter.*

## Question 5

**Check whether the client is the bottleneck.**

**Confirming it is the server:** the server reports non-zero queue depth and high utilization —
requests are waiting because the server is genuinely full.

**Confirming it is the client:** the server reports queue depth 0 and low utilization while
throughput is flat — the server always had spare capacity and simply was not given more work.

Until this check is done, the plateau tells you about your load generator, not your server.

*Tests: LO2 — the check that determines whether the whole measurement is meaningful.*

## Question 6

```markdown
# Benchmark Report

**Model:**          [name, parameter count, precision]
**Variant:**        [PyTorch / ONNX / vLLM, and any quantization]
**Hardware:**       [processor or GPU, core count, memory size and type]
**Memory bandwidth:** [GB/s] (calculated decode ceiling: [n] tok/s)
**Engine version:** [exact version]
**Workload:**       prompt [n] tokens, output [n] tokens, concurrency [n]
**Method:**         [n] warmup runs discarded, [n] measured runs, greedy decoding
**Conditions:**     [background load, power state, region if remote]
**Date:**           [date]

## Results

| Variant | TTFT p50 | TTFT p99 | TPOT p50 | tok/s | p50 | p90 | p99 | Spread |
|---------|----------|----------|----------|-------|-----|-----|-----|--------|

**Throughput convention:** [aggregate over wall-clock / per-request decode rate]
```

Full marks require: hardware, workload shape, concurrency, method including warmup, percentiles,
and variance. Credit for the throughput convention and the date.

*Tests: LO1 — the reporting standard, produced rather than recognized.*

## Question 7

**a)** They are at **13.0 ÷ 14 = 93% of their bandwidth ceiling.** The system is performing
essentially as physics allows. There is at most 7% left, and the last few percent of a ceiling is
never reachable. **Three weeks of work bought 7% and there is nothing meaningful remaining on this
path.**

**b) Diagnosed the bottleneck before optimizing.** A single ceiling calculation at the start would
have shown they began at 12.1 ÷ 14 = 86% — already close to the limit. Session and thread tuning
(module 5's lever 4) delivers tens of percent at best, and only when you are far from the ceiling.

**c) Quantization.** It is the only lever that changes the ceiling itself, by reducing the weight
bytes in the denominator. INT8 would roughly double the ceiling to 28 tok/s, at which point their
current tuning would have room to matter again.

*Tests: LO3 — the module's central discipline, framed as a costly mistake already made.*


---

# Lesson 6.1 — The Inference Dockerfile

**Module 6: Containerized Local Serving** · 12 minutes · Local Docker (CPU)

---

## Introduction

You know Docker. This course assumed it from the start.

What you may not have built is an *inference* container, and it differs from the web services you
have containerized in three ways that matter: the weights are multi-gigabyte and change on a
different schedule from the code, GPU access has to be verified rather than assumed, and startup
takes minutes during which the process is running and useless.

This module covers all three. It also starts spending money.

> **💰 Cost for this module: roughly $2–4**
>
> You will rent a GPU for about one to two hours at a rate of $0.30–$0.80/hour depending on the
> tier you choose. Lesson 6.3 covers provisioning and, more importantly, destroying it.
>
> **You are billed for the instance existing, not for using it.** Every lesson from here closes
> with a teardown reminder, and they are not decorative.

## How this differs from what you have built

| | Typical web service | Inference server |
|---|---|---|
| Image size | 50–500 MB | 3–10 GB before the model |
| Start to ready | ~1 second | 1–5 minutes |
| Hardware | Any | Specific GPU, specific driver |
| Biggest asset | Code | 3 GB of weights that are not code |

Each row has a consequence. This lesson handles the first, second, and third; lesson 6.2 handles
the fourth.

## Base image choice

CUDA images come in variants, and the size difference is large:

- **`devel`** — the full toolkit, compilers, headers. Multiple gigabytes. Needed **only** if you
  compile CUDA code at build time
- **`runtime`** — the libraries needed to *run* CUDA code. Substantially smaller
- **`base`** — minimal. Usually too minimal for a serving stack

**The rule:** if you must compile, build in `devel` and copy the artifacts into a `runtime` image
using a multi-stage build. For a straightforward vLLM install from wheels, `runtime` alone is
usually enough.

> **⚠️ CUDA version compatibility**
>
> Three things must agree: the **driver on the host**, the **CUDA runtime in your container**, and
> what your **serving library was built against**.
>
> Mismatches produce confusing failures whose error messages rarely name the actual problem. When
> something inexplicable happens on first run, check these three before debugging anything else.

## Layer ordering

Docker caches layers and invalidates everything after the first change. So order from **least
frequently changed to most frequently changed**:

1. System packages
2. Python dependencies
3. Application code

You know this pattern from web services. The stakes here are simply much higher: copying your
source tree before the dependency install turns a one-line change into a rebuild of a
multi-gigabyte layer.

## Why size matters more than usual

Tidiness is not cosmetic here, and there is a specific reason worth stating now:

> **In module 7, every cold start pulls this image.**
>
> Image size becomes latency. Latency becomes money on a scale-to-zero deployment.

So the usual reductions earn their keep:

- `--no-install-recommends` on system packages
- Clean package caches **in the same layer that created them** — a separate `RUN rm` does not
  shrink the earlier layer, it just adds a new one
- `pip install --no-cache-dir`
- A `.dockerignore` that excludes the model directory, `results.md`, and the virtual environment

That last one matters more than people expect: the build context is uploaded to the Docker daemon
before the build starts. A stray 3 GB model directory in your project folder slows **every single
build**, whether or not the Dockerfile references it.

## The Dockerfile

```dockerfile
# runtime, not devel: we install vLLM from wheels and compile nothing.
FROM nvidia/cuda:12.1.0-runtime-ubuntu22.04

# --- least frequently changed: system packages ---
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.10 \
        python3-pip \
        && rm -rf /var/lib/apt/lists/*
#          ^ same layer as apt-get update, or the cache stays in the image

WORKDIR /app

# --- dependencies before code, so a code change doesn't rebuild this ---
COPY requirements.txt .
RUN pip3 install --no-cache-dir -r requirements.txt

# --- most frequently changed: application code, last ---
COPY server.py health.py ./

# Weights are NOT here. See lesson 6.2.

ENV MODEL_ID="Qwen/Qwen2.5-1.5B-Instruct" \
    MAX_MODEL_LEN=4096 \
    MAX_NUM_SEQS=32

EXPOSE 8000

CMD ["python3", "server.py"]
```

And the `.dockerignore`:

```
qwen-onnx/
qwen-*.gguf
*.safetensors
results.md
venv/
.venv/
.git/
__pycache__/
```

## Caching, demonstrated

Build the image, then make a one-line change to `server.py` and rebuild.

**With correct layer ordering:** the system packages layer and the dependency layer both hit the
cache. Only the small `COPY server.py` layer and everything after it rebuilds. Seconds.

**With the source copied before the requirements install:** changing `server.py` invalidates the
copy, which invalidates the `pip install` that follows it. Minutes, and several gigabytes of
re-downloaded wheels.

Measure both on your own machine. The number makes the argument better than the explanation does.

## Practice

### 1. Fix a broken Dockerfile

Three problems. Find them and state the cost of each.

```dockerfile
FROM nvidia/cuda:12.1.0-devel-ubuntu22.04

WORKDIR /app
COPY . .

RUN apt-get update && apt-get install -y python3.10 python3-pip
RUN pip3 install -r requirements.txt

CMD ["python3", "server.py"]
```

<details>
<summary>Answers</summary>

**1. `devel` base image.** Nothing here compiles CUDA code. Costs several gigabytes of image size,
which becomes cold-start latency in module 7. Use `runtime`.

**2. `COPY . .` before the dependency install.** Any change to any file — including a README edit
— invalidates the cache for both the apt install and the pip install. Costs minutes on every
rebuild. Copy `requirements.txt` first, install, then copy the code.

**3. Package caches left in the image.** No `--no-install-recommends`, no `rm -rf
/var/lib/apt/lists/*`, no `--no-cache-dir` on pip. Costs hundreds of megabytes to a gigabyte of
dead weight, permanently, in the layer where it was created.

Bonus: `COPY . .` with no `.dockerignore` means the entire build context — potentially including
3 GB of model weights — is uploaded to the daemon on every build.
</details>

### 2. Predict the invalidation

Given the corrected Dockerfile from this lesson, which layers rebuild when you:

a) Edit `server.py`
b) Add a package to `requirements.txt`
c) Add a system package to the `apt-get install` line

<details>
<summary>Answers</summary>

**a)** Only `COPY server.py health.py` and everything after it. The apt and pip layers are cached.
Fast.

**b)** The `COPY requirements.txt` layer, the `pip install`, and everything after. The apt layer is
still cached. Slow, but the system packages are not re-fetched.

**c)** Everything. The apt layer is the first thing that changed, so nothing after it can be
reused. Slowest — which is exactly why it is first in the file, since it changes least often.
</details>

### 3. Write a `.dockerignore`

What must **not** enter the build context for this project, and why?

<details>
<summary>Answer</summary>

Model weights in any form (`*.safetensors`, `*.gguf`, the ONNX export directory), `results.md`,
the virtual environment, `.git`, and `__pycache__`.

**The reason:** the build context is packaged and sent to the Docker daemon before the build
begins. It is not filtered by what the Dockerfile actually uses. A 3 GB model directory sitting in
your project folder adds 3 GB of transfer to every build, even though `COPY . .` never runs.

Excluding the virtual environment matters too — it can be gigabytes, and copying a host venv into
a container is broken anyway, since the paths and binaries do not match.
</details>

## Key takeaways

- Inference containers are large, slow to start, and hardware-dependent — different constraints
  from web services
- Use **`runtime`** CUDA images unless you compile; multi-stage if you must
- Host driver, container CUDA runtime, and serving library must all be compatible
- **Order layers from least to most frequently changed**
- Clean caches in the layer that created them
- **Image size becomes cold-start latency, which becomes money in module 7**
- Keep the model out of the build context with `.dockerignore`

## What's next

Everything so far treats the image as code plus dependencies. The model weights are neither — they
are 3 GB, they change on a different schedule, and where you put them is a genuine architectural
decision with no universally correct answer.


---

# Lesson 6.2 — Weights Are Not Code

**Module 6: Containerized Local Serving** · 10 minutes · Local Docker (CPU)

---

## Introduction

The model is 3 GB. It changes on a different schedule from your code. It has to be somewhere the
container can read at startup.

There are three places to put it, they trade against each other in a real way, and the right answer
depends on facts about your deployment rather than on best practice. This lesson gives you the
three options and the rule for choosing.

> **💰 Still free — this lesson is local Docker on CPU.** Spend begins in lesson 6.3, and even there
> the GPU is free Colab.

## Option A — bake the weights into the image

```dockerfile
RUN python3 -c "from huggingface_hub import snapshot_download; \
    snapshot_download('Qwen/Qwen2.5-1.5B-Instruct', local_dir='/models/qwen')"

ENV MODEL_PATH=/models/qwen
```

**What you get:** the fastest possible startup. The weights are already on local disk when the
container starts — no download, no mount to arrange.

**What it costs:** the image grows by the model size. Every cold start on a new machine pulls all
of it. And changing the model means rebuilding a very large image and re-pushing it.

**Best when:** the model rarely changes, cold starts are frequent, and registry bandwidth is good.

## Option B — mount the weights as a volume

```bash
docker run --gpus all \
    -v /host/models/qwen:/models/qwen:ro \
    -e MODEL_PATH=/models/qwen \
    -p 8000:8000 \
    inference-server
```

**What you get:** a small image. Weights are managed separately and shared across every container
on that host. Startup is fast.

**What it costs:** the volume must exist on every host you deploy to. That is trivial on a machine
you control and awkward-to-impossible on managed platforms, many of which offer no persistent
storage at all.

**Best when:** developing locally, or running multiple containers on hosts you manage.

## Option C — download at startup

```python
# in server.py, at startup
from huggingface_hub import snapshot_download

path = snapshot_download(
    os.environ["MODEL_ID"],
    cache_dir="/cache",          # persists between invocations IF the platform caches it
)
```

**What you get:** a small image. The model is chosen at runtime by configuration, so updating it
requires no rebuild at all — change an environment variable.

**What it costs:** every cold start pays a multi-gigabyte download.

**Best when:** the model changes often, or you serve several models from one image — and cold
starts are rare because the server is long-running.

## Choosing

> **The rule**
>
> - **Frequent cold starts** → bake
> - **Frequent model changes** → download
> - **Local development** → mount

And the nuance that makes option C viable in production: **many platforms cache the download
between invocations.** A serverless worker that pulls the model on first start may find it already
in a cached volume on the next one, turning a repeated cost into a one-time cost. Module 7
measures exactly this on a real scale-to-zero deployment.

## The comparison

| Strategy | Image size | Cold start | Warm start | Model change requires |
|---|---|---|---|---|
| **Baked** | large | slow pull, fast load | fast | image rebuild + push |
| **Mounted** | small | fast — but needs the volume | fast | replace files on host |
| **Downloaded** | small | slow on every cold start | fast | config change only |

You will fill this table with your own measured durations in lesson 6.4, exercise 4.

## Secrets

Private model repositories need an access token. Handle this correctly, because the wrong way is
not recoverable.

```dockerfile
# ❌ NEVER DO THIS
ARG HF_TOKEN
RUN echo $HF_TOKEN > /root/.huggingface/token
```

```bash
# ✅ Inject at runtime
docker run --gpus all \
    -e HF_TOKEN="$HF_TOKEN" \
    inference-server
```

> **⚠️ A token in a layer is in the image permanently**
>
> Docker images are a stack of layers, and every layer is preserved. Writing a secret in one layer
> and deleting it in a later layer does **not** remove it — the earlier layer still contains it,
> and anyone who pulls the image can extract it.
>
> This is the same reason `git` history leaks credentials that were "deleted." The delete is a new
> state, not an erasure of the old one.
>
> **Tokens are injected at runtime. Always.**

## Practice

Choose a strategy for each scenario and justify it in one sentence.

**1.** A production endpoint serving one fixed model, running continuously for months.

**2.** A serverless endpoint that scales to zero and receives sporadic traffic.

**3.** A research platform where users select from twenty different models.

<details>
<summary>Answers</summary>

**1. Baked, or downloaded-once.** Cold starts are rare either way — the server starts once and runs
for months — so the cold-start cost barely matters. The deciding factor is operational convenience:
baking gives you one immutable artifact that is easy to roll back; downloading gives you model
updates without a rebuild. Either is defensible.

**2. Baked, and keep the image as small as possible.** Every cold start pays the pull, so you want
the pull to be the *only* cost — not a pull followed by a 3 GB download. This is where lesson 6.1's
image-size discipline pays off directly.

**3. Downloaded, with a shared cache.** Baking twenty models into one image is absurd — the image
would be enormous and 95% of it unused on any given request. Download on demand, cache aggressively,
and accept the first-use cost for each model.
</details>

## Key takeaways

- Three strategies — **bake, mount, download** — each trading image size against cold-start time
- **Cold-start frequency** and **model-change frequency** decide between them
- Volumes are excellent locally and often unavailable on managed platforms
- **Never bake a token into a layer.** Deleting it in a later layer does not remove it
- Platform-level caching is what makes runtime download viable at scale

## What's next

The image is designed. Now it needs a GPU to run on — one you do not own yet — and it needs to be
able to prove it actually got one.

That proof is not optional. A container that silently falls back to CPU produces correct answers at
one-fiftieth the speed, and nothing in the logs will tell you.


---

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


---

# Lesson 6.4 — Lab: Ship the Container

**Module 6: Containerized Local Serving** · 12 minutes · Local Docker (CPU) + Colab (GPU)

---

## Introduction

One concept left, and it is the most transferable idea in this module. Then you build and ship.

## Health is not readiness

Two questions that sound the same and are not:

> **Liveness** — is the process alive? If no, restart it.
>
> **Readiness** — can it serve a request right now? If no, do not send it traffic.

For a typical web service these are nearly simultaneous. The process starts, the framework
initializes, the port opens, and it can serve — all within a second. People conflate them without
ever paying for it.

**For an inference server they are minutes apart.**

The container starts. The process runs. The HTTP port opens and accepts connections. And then the
model spends the next several minutes loading weights into memory. During that entire window the
process is perfectly alive and completely unable to answer.

### What goes wrong if you conflate them

**Under load:** the orchestrator sees a live process, marks it ready, and routes traffic to a model
that is still loading. Those requests time out or error.

**During a rolling update — the expensive one:** you deploy a new version. The orchestrator starts
the new container, sees the port open, concludes it is healthy, and **terminates the old one**. The
new container is still loading. You now have zero capacity, and a routine deploy caused it.

## Implementing both

```python
from fastapi import FastAPI, Response

app = FastAPI()
state = {"model": None, "ready": False}


@app.on_event("startup")
async def load_model():
    """Runs after the HTTP server is already accepting connections."""
    state["model"] = load_the_model()          # minutes

    # Warmup: forces lazy initialisation, allocates buffers, and — critically —
    # proves the model can produce a token on the device we think it's on.
    state["model"].generate("warmup", max_tokens=1)

    state["ready"] = True


@app.get("/health")
async def health():
    """Liveness. The process is up. Says nothing about the model."""
    return {"status": "alive"}


@app.get("/ready")
async def ready(response: Response):
    """Readiness. Safe to route traffic."""
    if not state["ready"]:
        response.status_code = 503
        return {"status": "loading"}
    return {"status": "ready"}
```

**The warmup inference earns its seconds.** It catches lazy initialization that a real user would
otherwise pay for, and it catches the silent CPU fallback from lesson 6.3 — a model that cannot
reach the GPU will fail here or take conspicuously long, before any traffic arrives.

> **⚠️ Check what your framework's health endpoint actually means.** vLLM provides one. Do not assume
> its semantics match what your orchestrator will assume. Read what it reports, and add your own
> readiness endpoint if the distinction you need is not the one it makes.

## The timeline

```
t=0s    docker run
        ├── liveness:  ✗ (no server yet)
        └── readiness: ✗

t=3s    HTTP server accepting connections
        ├── liveness:  ✓  ← "the process is alive"
        └── readiness: ✗  ← "but it cannot serve"

        ┌──────────────────────────────────────┐
        │  THE GAP — minutes long              │
        │  Conflating the two sends traffic    │
        │  here, or kills the old version here │
        └──────────────────────────────────────┘

t=140s  model loaded, warmup complete
        ├── liveness:  ✓
        └── readiness: ✓  ← NOW route traffic
```

---

# Track A — Container engineering (local Docker, CPU)

**All of this runs on your laptop. No GPU, no spend.**

Everything that makes an inference container correct — layer ordering, image size, weight strategy,
health and readiness, cold-start composition — is testable on CPU. The container you build here is
the same artifact you deploy to a GPU in module 7.

## Exercise A1 — Build it

Write the Dockerfile using lesson 6.1's structure. Build for CPU:

```dockerfile
FROM python:3.10-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip3 install --no-cache-dir -r requirements.txt

COPY server.py health.py ./

ENV MODEL_ID="Qwen/Qwen2.5-1.5B-Instruct" \
    MAX_MODEL_LEN=4096

EXPOSE 8000
CMD ["python3", "server.py"]
```

> **Note the base image.** This is `python:3.10-slim`, not a CUDA image, because this container
> targets CPU. Your **GPU** image — built in module 7 for the Hugging Face endpoint — uses
> `nvidia/cuda:12.1.0-runtime-ubuntu22.04` as lesson 6.1 described. Same Dockerfile structure, one
> line different. Build both; keep both.

**Record the image size** for each.

## Exercise A2 — Prove the layer-caching argument

Build, then change one line in `server.py` and rebuild. Time both.

Then move `COPY server.py` **above** `RUN pip3 install`, and repeat.

```
correct ordering, code change:   ______ s
broken ordering, code change:    ______ s
```

The number makes lesson 6.1's argument better than the explanation does.

## Exercise A3 — Health and readiness

Implement both endpoints. Start the container and poll both while the model loads:

```bash
while true; do
  echo "$(date +%s) health=$(curl -s -o /dev/null -w '%{http_code}' localhost:8000/health) \
ready=$(curl -s -o /dev/null -w '%{http_code}' localhost:8000/ready)"
  sleep 1
done
```

Record the timeline:

```
liveness first returned 200 at:   ______ s
readiness first returned 200 at:  ______ s
THE GAP:                          ______ s
```

**Write that gap into `results.md`.** It is the window during which a misconfigured orchestrator
breaks your service — and on CPU it will be *longer* than on GPU, which makes the point more
vividly, not less.

## Exercise A4 — Cold start, three ways

Measure time from `docker run` to readiness under each strategy from lesson 6.2.

| Strategy | Image size | Pull time | Load time | Total to ready |
|---|---|---|---|---|
| Baked | | | | |
| Mounted | | | | |
| Downloaded | | | | |

Remove the image locally first (`docker rmi`) so the pull is real rather than cached.

**Choose one for your module 7 deployment** and justify it in one sentence against your own numbers.

---

# Track B — GPU behaviour (Colab)

**Free. About eight minutes. No Docker — see lesson 6.3 for why.**

## Exercise B0 — Produce the AWQ variant

Module 4 quantized to **GGUF**, which is right for llama.cpp on a laptop and wrong for vLLM. Now that
you have a GPU, produce the variant your server actually serves — AWQ quantization needs a GPU even
though the result runs anywhere.

```python
!pip install -q autoawq

from awq import AutoAWQForCausalLM
from transformers import AutoTokenizer

model = AutoAWQForCausalLM.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")

model.quantize(tokenizer, quant_config={
    "w_bit": 4, "q_group_size": 128, "zero_point": True, "version": "GEMM",
})
model.save_quantized("qwen-awq-int4/")
tokenizer.save_pretrained("qwen-awq-int4/")
```

Record conversion time and output size; compare against your module 4 GGUF numbers.

**Push it to your Hugging Face account** so module 7 can deploy it without re-quantizing:

```python
from huggingface_hub import HfApi
from google.colab import userdata

HfApi(token=userdata.get('HF_TOKEN')).upload_folder(
    folder_path="qwen-awq-int4/",
    repo_id="<your-username>/qwen2.5-1.5b-awq",
    repo_type="model",
)
```

> **Two variants, two purposes.** GGUF INT4 is what you measured on CPU in modules 4 and 5. AWQ INT4
> is what you deploy from here on. Same idea, two formats, and **their throughput numbers are not
> interchangeable** — label the rows in `results.md` accordingly.

## Exercise B1 — Verify the GPU

Both checks from lesson 6.3:

```python
!nvidia-smi
```
```python
import torch
print(torch.cuda.is_available(), torch.cuda.get_device_name(0))
```

> **Do not proceed until both pass.** Every number below depends on it, and silent CPU fallback
> would make all of them worthless without telling you.

## Exercise B2 — Benchmark on GPU

Run the module 5 harness against vLLM on the T4, using both workload shapes and your AWQ variant.

This is your **first properly measured GPU row** in `results.md`:

```
CPU PyTorch FP16 (module 1):   ______ tok/s
CPU container (track A):       ______ tok/s
Colab T4, AWQ INT4:            ______ tok/s
improvement over module 1:     ______ ×
```

**Copy these into your local file immediately.** Colab's filesystem is ephemeral.

## Track B teardown

> **Runtime → Disconnect and delete runtime.** Closing the tab does not release the GPU.

---

## Key takeaways

- **Liveness means alive. Readiness means able to serve.** For inference they are minutes apart
- Conflating them causes timeouts under load and **outages during rolling updates**
- Put a **warmup inference** in the readiness check — it also catches silent CPU fallback
- **Container correctness is testable on CPU.** Layer ordering, weight strategy, and readiness need
  no GPU
- **Cold start = pull + load + warmup**, and your weight strategy decides how it splits
- You now have a CPU image, a GPU image, an AWQ variant on the Hub, and a measured GPU baseline
- Disconnect the Colab runtime

## What's next

Your container runs on your laptop, and you have measured what the same model does on real GPU
hardware.

Module 7 puts the container on infrastructure you do not own — and works out exactly what that costs,
in dollars per million tokens, against throughput you measured yourself.


---

# Module 6 Quiz — Containerized Local Serving

**7 questions · ~20 minutes · Open notes**

---

## Question 1 — Practical

Find the problems in this Dockerfile. For each, state the cost.

```dockerfile
FROM nvidia/cuda:12.1.0-devel-ubuntu22.04

WORKDIR /app
COPY . .

RUN apt-get update && apt-get install -y python3.10 python3-pip
RUN pip3 install -r requirements.txt

ARG HF_TOKEN
RUN echo $HF_TOKEN > /root/.cache/huggingface/token

CMD ["python3", "server.py"]
```

---

## Question 2 — Diagnosis

Your container is running on a rented A10G instance. It starts cleanly, answers requests correctly,
and produces **4 tokens/sec**.

**a)** What is almost certainly wrong?
**b)** List, in order, the four things you would check.
**c)** Why did nothing in the logs indicate a problem?

---

## Question 3 — Scenario

Choose a weight-loading strategy for each and justify in one sentence.

**a)** A serverless endpoint with scale-to-zero, receiving traffic in unpredictable bursts.
**b)** A development setup where you are testing four different quantization levels of the same
model on one machine.
**c)** A production endpoint serving one fixed model, running continuously.

---

## Question 4 — Short answer

A team deploys a new version of their inference service using a rolling update. The orchestrator
starts the new container, sees the HTTP port respond, marks it healthy, and terminates the old
container.

The service is completely unavailable for four minutes.

**a)** What went wrong?
**b)** What specifically should they change?
**c)** Why did this not happen in their staging environment, which uses a much smaller model?

---

## Question 5 — Calculation

You need to serve a model with these properties on a rented GPU:

```
parameters          3 B, FP16
num_hidden_layers   32
num_key_value_heads 4
head_dim            128
max_model_len       8,192
max_num_seqs        24
```

**a)** Compute the total VRAM requirement including 2 GB of headroom.
**b)** Which is the smallest suitable tier: 16 GB, 24 GB, or 40 GB?
**c)** If only the 16 GB tier were available, name two settings you could change and the cost of
each.

---

## Question 6 — Multiple choice

Why does a warmup inference belong in the readiness check rather than being skipped to save
startup time?

- **A.** It reduces the model's memory footprint
- **B.** It pays lazy initialization costs before real traffic arrives, and verifies the model can
  actually produce a token on the expected device
- **C.** It is required by most orchestrators
- **D.** It improves the model's output quality

---

## Question 7 — Cost reasoning

You rent a GPU at **$0.65/hour** for a lab session.

**a)** You work for 90 minutes and destroy the instance. Cost?
**b)** You stop the instance instead of destroying it, and the attached 100 GB volume bills at
$0.10/GB/month. What does a month of that cost?
**c)** State the operational rule in one sentence.

---
---

# Answer Key

## Question 1

**Four problems:**

1. **`devel` base image.** Nothing compiles CUDA code here. Costs several gigabytes of image size,
   which becomes cold-start pull latency in module 7. Use `runtime`

2. **`COPY . .` before the dependency install.** Any file change invalidates both the apt and pip
   layers. Costs minutes on every rebuild. Copy `requirements.txt` first, install, then copy code.
   Also: with no `.dockerignore`, the entire build context — potentially including gigabytes of
   model weights — is uploaded to the daemon on every build

3. **Package caches retained.** No `--no-install-recommends`, no `rm -rf /var/lib/apt/lists/*` in
   the same layer, no `--no-cache-dir` on pip. Costs hundreds of megabytes of permanent dead weight

4. **The token is baked into a layer.** This is the serious one. **A secret written into a layer is
   in the image permanently** and recoverable by anyone who pulls it — deleting it in a later layer
   does not remove it. Inject tokens at runtime with `-e HF_TOKEN`, never at build time

Full marks require identifying the token as a security problem distinct from the efficiency
problems.

*Tests: LO1 — including the non-recoverable mistake.*

## Question 2

**a) It is running on CPU.** An A10G serving a small model should produce hundreds of tokens per
second. Four tok/s is laptop territory.

**b) In order:**

1. `torch.cuda.is_available()` **inside the container** — fastest and most definitive
2. Was `--gpus all` actually passed to `docker run`?
3. `nvidia-smi` inside the container — is the device visible at all?
4. Is the container toolkit installed on the host, and is the container's CUDA version compatible
   with the host driver?

**c) Because CPU fallback is not an error.** The framework found no GPU, used the CPU, and produced
correct results. Nothing failed. The only symptom is speed, which is why a throughput number wildly
below what the hardware should deliver must be treated as a signal rather than an acceptable
result.

*Tests: LO2 — the silent failure and the diagnostic order.*

## Question 3

**a) Bake the weights into the image.** Every cold start pays the image pull, so you want that pull
to be the only cost — not a pull followed by a multi-gigabyte download. Keep the image otherwise
minimal.

**b) Mount as a volume.** Four variants on one machine you control: mounting lets you swap models
without rebuilding, and all four share one host directory. Baking would mean four large images.

**c) Bake, or download-once.** Cold starts are rare for a continuously running server, so the
cold-start cost barely matters. The deciding factor is operational preference: baking gives one
immutable artifact that is easy to roll back; downloading allows model updates without a rebuild.
Either is defensible.

*Tests: LO1 — the strategy trade-off applied to distinct situations.*

## Question 4

**a) They conflated liveness with readiness.** The HTTP port opened seconds after container start,
but the model needed four more minutes to load into VRAM. The orchestrator saw an open port,
concluded the new version was healthy, and killed the only working instance.

**b)** Implement a **separate readiness endpoint** that returns 503 until the model is fully loaded
and has completed a warmup inference, and configure the orchestrator to gate traffic and rolling
updates on **readiness**, not liveness. Also increase the health check grace period to exceed the
measured load time.

**c) Because staging used a small model that loaded in a few seconds.** The gap between "port open"
and "model ready" was small enough to be invisible. The bug was always present; the small model
hid it.

This is worth noting generally: **staging environments that differ in scale hide exactly the timing
bugs that matter in production.**

*Tests: LO3 — the failure mode and why it escapes testing.*

## Question 5

**a)**
```
weights     3e9 × 2 = 6.0 GB
KV/token    2 × 32 × 4 × 128 × 2 = 65,536 bytes = 64 KB
KV total    64 KB × 8,192 × 24 ≈ 12.6 GB
headroom    2.0 GB
                     ────────
total              ≈ 20.6 GB
```

**b) The 24 GB tier.** 16 GB is insufficient; 40 GB is wasteful.

**c)** Two options for a 16 GB card (need to save ~4.6 GB):

- **Reduce `max_num_seqs` to 16.** KV drops to ~8.4 GB, total ~16.4 GB — still marginal, so 14
  sequences. Costs: about 40% less concurrent capacity
- **Reduce `max_model_len` to 4,096.** KV halves to ~6.3 GB, total ~14.3 GB. Fits comfortably.
  Costs: conversations are capped at half the length
- **Quantize to INT8.** Weights drop to 3 GB, total ~17.6 GB — still slightly over, so combine with
  one of the above. Costs: measurable quality change

Note that the KV cache dominates here (12.6 GB versus 6 GB of weights), so **the settings that
control cache are the effective levers** — quantization alone does not solve it. Full marks for
noticing this.

*Tests: LO4 — instance sizing, and recognizing which term dominates.*

## Question 6 — **B**

The warmup pays lazy initialization — kernel compilation, buffer allocation — before a real user
would have to, and it **proves the model can actually produce a token on the device you think it is
on**. That second property catches the silent CPU fallback from question 2 before any traffic
arrives.

- **A** is false
- **C** is false — it is a design choice, not a requirement
- **D** is false; warmup does not affect output quality

*Tests: LO3 — why the check earns its seconds.*

## Question 7

**a)** `1.5 hours × $0.65 = $0.98`

**b)** `100 GB × $0.10 = $10.00/month` — for a machine doing nothing.

**c)** **Destroy instances rather than stopping them; stopped instances still bill for attached
storage, and you are charged for existence rather than use.**

Credit for noting that $10/month is small individually but that this is exactly how forgotten
resources accumulate — and that the instance itself, if left running rather than stopped, would be
$468/month.

*Tests: LO4 — the cost discipline the module enforces.*


---

# Lesson 7.1 — Who Manages What

**Module 7: Hosted and Rented GPU Deployment** · 10 minutes · Hugging Face

---

## Introduction

Module 6 built your container locally and measured what the model does on a real GPU. You still own
every decision: the image, the engine, the weights, the readiness check.

There are other people willing to do some of that. This lesson is about what they do, what they
charge, and how to decide — framed as a spectrum rather than a product list, so the framework
survives the products changing.

> **💰 Module 7 total: roughly $3–8.** This module creates more billable resources than any other,
> including one kind that looks idle while billing. The teardown checklist in lesson 7.4 is
> required.

## The spectrum of responsibility

| You manage | Self-hosted GPU (module 6) | Rented pod | Managed endpoint | Commercial API |
|---|---|---|---|---|
| Hardware | ✓ | ✗ | ✗ | ✗ |
| OS and drivers | ✓ | mostly | ✗ | ✗ |
| Container | ✓ | ✓ | ✓ | ✗ |
| Serving engine | ✓ | ✓ | sometimes | ✗ |
| Scaling | ✓ | ✓ | ✗ | ✗ |
| Model choice | ✓ | ✓ | ✓ | ✗ |

Read left to right: **you give up control and gain time.**

Now look at the bottom row. **Model choice survives almost the whole way across.** You can run your
own quantized fine-tune on a fully managed endpoint. It only disappears at the commercial API.

That is the real dividing line — not "managed versus self-hosted" but **"hosting a model" versus
"buying tokens."** Everything to the left of the last column is you running your model on someone
else's computer. The last column is someone else running their model.

## What you actually buy

Moving right on the spectrum, you get:

- **Autoscaling** — capacity that tracks demand without you writing it
- **TLS and a stable URL** — real work you no longer do
- **Health monitoring and restarts** — the orchestration around your module 6 readiness endpoint
- **A deployment path** that does not require understanding the infrastructure

And you give up:

- **Control over the serving engine** and its configuration
- **Some portability** — though far less than you might think, if you bring your own container
- **Margin** — the platform's markup over raw compute, which is how they stay in business

## The decision framework

Five questions. The specifics of any platform will change; these will not.

**1. How much traffic, and how variable?**
Steady traffic favours persistent capacity. Spiky traffic favours something that scales to zero.

**2. How sensitive is latency?**
Scale-to-zero means some users pay a cold start. Whether that is acceptable is a product question.

**3. How much operations time do you have?**
**Engineers systematically undervalue this.** An hour a week of your time managing infrastructure
is, at most salaries, more expensive than a great deal of platform markup.

**4. Do you need a specific model or a fine-tune?**
If yes, commercial APIs are out and the rest of the spectrum is open.

**5. Are there data-residency or privacy constraints?**

> **Question 5 often decides the matter before cost is consulted.**
>
> For many organizations the reason to self-host is not price. It is that the data cannot leave a
> particular network or jurisdiction. A cost analysis that ignores this is answering a question
> nobody asked.

## Three organizations, three correct answers

**A startup. 500 requests/day. One engineer.**
→ **Managed endpoint with scale-to-zero.** Their engineer's time is worth far more than the markup,
and 500 requests a day cannot justify a dedicated GPU sitting idle 99% of the time.

**A scale-up. 50 requests/second, steady. A platform team.**
→ **Self-hosted or rented pods** (module 7, lesson 7.3). At that volume the accumulated markup exceeds the salary cost of
managing it, and utilization is high enough that dedicated capacity is genuinely efficient.

**A hospital. Moderate traffic. Strict data residency.**
→ **Self-hosted, on-premises.** Cost is not the deciding factor, and the analysis should say so
rather than pretending the constraint is economic.

## Practice

Place each on the spectrum and give the deciding factor in one sentence.

**1.** An internal tool for 30 employees, used a few times a day each, built by a team with no
infrastructure experience.

**2.** A consumer app with unpredictable traffic spikes, currently spending $12,000/month on a
commercial API, with an engineering team of eight.

**3.** A legal firm processing client documents, moderate steady volume, subject to
confidentiality obligations.

**4.** A prototype being demoed to investors in two weeks. Nobody knows what the traffic will be.

<details>
<summary>Answers</summary>

**1. Managed endpoint, probably with scale-to-zero.** Deciding factor: no infrastructure
experience. Thirty employees using it a few times a day is trivial volume; the cost of the team
learning to operate GPUs vastly exceeds the platform markup.

**2. Worth investigating self-hosting seriously.** $12,000/month is enough to fund dedicated
capacity and someone's time. Deciding factor: volume high enough that the markup is material, plus
a team large enough to absorb the operational load. The spiky traffic complicates it — you would
need to size for peak or handle burst overflow — and lesson 7.4's arithmetic is exactly how you
would settle it.

**3. Self-hosted or a private endpoint with contractual guarantees.** Deciding factor:
confidentiality obligations, not cost. The analysis starts with what is permitted and only then
considers price.

**4. A commercial API.**

> This is the one people in a self-hosting course forget. You have two weeks, unknown traffic, and
> a demo to deliver. A commercial API needs no infrastructure, no capacity planning, and no GPU
> quota request. Ship the prototype, learn what the traffic actually looks like, and revisit the
> decision with data.
>
> **Recognizing when not to self-host is part of this objective.**
</details>

## Key takeaways

- Deployment is a **spectrum of responsibility**, not a list of products
- You trade control for time; **model choice survives until the commercial API**
- Five deciding questions: traffic volume, traffic variability, latency sensitivity, ops capacity,
  and data constraints
- Engineers systematically **undervalue their own operations time**
- Data-residency constraints frequently decide the question before cost is considered
- **Sometimes the right answer is not to self-host**

## What's next

Start at the managed end of the spectrum, where the platform does the most and you do the least —
and see what it costs in both dollars and control.


---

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

The case study "Deploying a GGUF Model on a Hugging Face Inference Endpoint" (in the Case Studies
appendix at the end of this document) walks that path end to end on a real, much larger model (27B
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


---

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


---

# Lesson 7.4 — Lab: Two Landlords

**Module 7: Hosted and Rented GPU Deployment** · 15 minutes · Hugging Face

---

## Introduction

This is the most valuable arithmetic in the course.

Every engineer deploying an LLM eventually gets asked "should we self-host or use an API?" The
honest answer requires numbers most people never compute, and the comparison most people *do*
compute is wrong in a specific, predictable way.

By the end of this lab you can answer that question for any deployment in about five minutes, and
you will know which term dominates.

## The formula

> **📐 Cost per million tokens**
>
> ```
>                         hourly rate
> $ per million tokens = ───────────────────────  ×  1,000,000
>                        tokens/sec  ×  3,600
> ```

Worked example. A GPU at **$1.20/hour** producing **800 tokens/sec**:

```
tokens per hour = 800 × 3,600 = 2,880,000
$ per million   = 1.20 ÷ 2.88 = $0.42
```

Forty-two cents per million tokens. That looks excellent next to commercial API pricing.

**It is also wrong**, because it assumes the GPU produces 800 tokens/sec every second of every
hour you pay for.

## The correction that changes everything

> **📐 Effective cost**
>
> ```
> effective $/M tokens  =  $/M tokens  ÷  utilization
> ```

Same GPU, same throughput, different utilization:

| Utilization | Effective $/M tokens |
|---|---|
| 100% | $0.42 |
| 50% | $0.83 |
| 25% | $1.67 |
| **10%** | **$4.17** |
| 5% | $8.33 |

The hardware did not change. The throughput did not change. **The cost per useful token grew
tenfold**, because you rented 3,600 seconds per hour and used 360 of them.

> **⚠️ Most self-hosting cost comparisons are wrong, and this is why**
>
> They compute the 100% number and compare it against a commercial API's list price. A dedicated
> instance serving modest traffic achieves nothing close to 100% — 10–25% is typical for a service
> that is not saturated.
>
> A comparison that ignores utilization will recommend self-hosting in cases where it is several
> times **more** expensive than buying tokens.
>
> **When someone asks you whether to self-host, this is the correction to make first.**

## The second thing people get wrong

**The throughput in the denominator must be measured, not quoted.**

It depends on the workload shape, which module 5 established changes everything. Cost per million
tokens for a chat workload and a summarization workload on identical hardware are **different
numbers**, because the hardware produces different token rates for each.

A vendor's throughput figure was measured on a workload chosen to look good. Yours must be measured
on the workload you will actually run — which is why lesson 5.4 built a harness that records its
conditions.

## Exercise 1 — Deploy

**Required — Hugging Face Inference Endpoint.** Deploy your module 6 GPU image, pointed at the AWQ
weights you pushed to the Hub in lesson 6.4.

- Instance: smallest GPU tier your sizing arithmetic supports
- **Minimum replicas 0**, 15-minute scale-to-zero timeout — you need this for exercise 3
- Security: Protected
- Note the region

Confirm it answers a request.

**Optional — RunPod serverless.** If you have a RunPod account with credit, deploy the same image
there and carry it through the remaining exercises as a fourth row. It requires a separate account
and payment method, so it is not required.

> **You can complete every exercise, including the cost comparison and both recommendations, with
> the Hugging Face endpoint alone.** RunPod adds a data point about a different pricing model
> (per-second versus per-hour); it does not change the method or the conclusions.
>
> Where an exercise below says "for each deployment," apply it to whichever you have.

## Exercise 2 — Benchmark both

Run the module 5 harness against both endpoints, using the same two workload shapes from lesson
5.4.

Record TTFT, TPOT, throughput, and percentiles.

> **⚠️ These numbers include network latency**
>
> Your local measurements did not have a network in them. A remote endpoint's TTFT includes the
> round trip to wherever you deployed it — potentially 50–200 ms before the model does anything.
>
> **Record the region you deployed to.** Comparing a remote TTFT against a local one without
> accounting for the network is exactly the unstated-conditions error module 5 warned about, and
> you would wrongly conclude the endpoint is slower than your laptop at prefill.
>
> TPOT is much less affected — it measures the gap between streamed tokens, which is dominated by
> generation rather than round trips.

## Exercise 3 — Measure cold starts

**On the Hugging Face endpoint**, whose scale-to-zero gives you a genuine cold start to measure —
this is exactly why exercise 1 set minimum replicas to 0.

Following lesson 7.3's procedure:

1. Idle past the timeout
2. Measure first-request latency
3. Immediately measure a warm request
4. Repeat three times

```
cold start (median):  ______ s
warm request:         ______ s
the difference:       ______ s
```

Get the component breakdown from the platform logs if available:

```
container pull:  ______ s
weight load:     ______ s
engine warmup:   ______ s
```

Then, using lesson 7.3's practice: **which component would you attack first, and what would you
expect to gain?**

## Exercise 4 — Build the cost table

Four rows, three utilization levels, each row using **its own measured throughput**.

| Option | $/hour | Measured tok/s | $/M @ 100% | $/M @ 25% | $/M @ 5% |
|---|---|---|---|---|---|
| Self-managed pod (module 6) | | | | | |
| HF endpoint, always-on | | | | | |
| RunPod serverless | per-second | | *(see note)* | | |
| Commercial API | list price | n/a | *(fixed)* | *(fixed)* | *(fixed)* |

Two rows behave differently and that is the point:

**Serverless** is largely **insensitive to utilization** — you pay per second of execution, so
idle hours cost nothing. Its column values barely change across the three utilization levels. That
insensitivity is its entire value proposition, and the table makes it visible.

**The commercial API** has a fixed price per token regardless of your utilization. It is the
**benchmark self-hosting must beat at *your* utilization**, not at 100%.

Record the date you looked up each price.

## Exercise 5 — Answer the two questions

Using your own table:

**a) Which option would you choose for 100 requests/day?**

**b) Which for 100 requests/second?**

Write two or three sentences for each, citing the specific rows that decide it.

> **These must be different answers.**
>
> If you reached the same conclusion for both, you have either made an arithmetic error or applied
> the same utilization figure to both — which is the mistake this entire lesson exists to prevent.

<details>
<summary>What the reasoning should look like</summary>

**100 requests/day.** Assume 400 tokens each: 40,000 tokens/day, or ~1.2M tokens/month. At a pod's
800 tok/s, that is about 50 seconds of actual compute per day — utilization around **0.06%**. The
$/M at that utilization is astronomical. Serverless or a commercial API is obviously correct, and
between them the deciding factors are cold-start tolerance and whether you need your own model.

**100 requests/second.** At 400 tokens each, that is 40,000 tokens/sec of demand — far beyond one
GPU, so you need several, and they will be **saturated**. Utilization approaches 100%, which is
where dedicated capacity is at its most efficient and where the markup on managed platforms
becomes material. Pods or self-hosted, sized from your saturation curve.

**The crossover** is where your traffic keeps a GPU busy enough that its hourly cost divided by
useful tokens beats the per-token price of buying them. Your table shows you roughly where that
is.
</details>

## Exercise 6 — Stop the billing

> **💰 Required. This module creates the most billable resources of any in the course, and one of
> them looks idle while billing.**

**If you are continuing to module 8 soon — pause:**

- [ ] Hugging Face endpoint → **Pause**. Confirm the state reads *Paused*, not *Running*
- [ ] RunPod (if used): stop the serverless deployment; **destroy** any persistent pod
- [ ] **Settings → Billing** — confirm charges have stopped

Pausing preserves the whole configuration, so module 8 can resume the same endpoint in a couple of
minutes rather than rebuilding it.

**If you are finished with the course — delete:**

- [ ] Hugging Face endpoint → **Settings → Delete endpoint**
- [ ] Confirm it no longer appears in your endpoint list
- [ ] RunPod (if used): delete the deployment, destroy pods, delete orphaned network volumes
- [ ] Colab: **Runtime → Disconnect and delete runtime**
- [ ] Check each platform's billing page

> An endpoint with minimum replicas above zero bills continuously and shows no activity. It looks
> like nothing is happening because nothing is happening — you are paying for a GPU to idle.
>
> **Pausing takes one click and does not depend on your scaling configuration being correct.** That
> is why it is the habit to build, rather than relying on scale-to-zero to save you.

## Key takeaways

- **`$/M tokens = hourly rate ÷ (tokens/sec × 3,600) × 1,000,000`**
- **Divide by utilization**, and utilization dominates the result far more than the hourly rate
- Most self-hosting comparisons are wrong because they assume 100% utilization
- **Throughput must be your measurement, at your workload shape** — not a vendor's figure
- Serverless trades a per-second premium for **insensitivity to utilization**
- The commercial API's fixed price is the bar to beat **at your utilization**
- Remote measurements include network latency; record the region
- Low volume and high volume have genuinely different right answers
- **Delete everything and confirm**

## What's next

These platforms handle the infrastructure and, in exchange, limit what you can change.

Module 8 goes where most production LLM systems actually live — the hyperscalers — where you get
the control back along with the responsibility, the identity management, and the obligation to make
the thing observable.


---

# Module 7 Quiz — Hosted and Rented GPU Deployment

**8 questions · ~30 minutes · Open notes · Calculator required**

---

## Question 1 — Calculation

A GPU instance costs **$2.40/hour** and your measured throughput on it is **1,200 tokens/sec**.

**a)** Compute cost per million tokens at 100% utilization.
**b)** Recompute at 15% utilization.
**c)** State in one sentence why (b) is the number that matters for most deployments.

---

## Question 2 — The full calculation

Same instance: **$2.40/hour**, **1,200 tokens/sec** measured.

Your service handles **5,000 requests/day**, averaging **350 output tokens** each.

**a)** How many tokens per day?
**b)** How many seconds of actual compute per day?
**c)** What is your utilization if you run this instance continuously?
**d)** What is your effective cost per million tokens?
**e)** A commercial API charges **$0.30 per million tokens**. What do you recommend, and by what
factor?

---

## Question 3 — Multiple choice

Which term has the largest effect on effective cost per million tokens for a typical low-volume
self-hosted deployment?

- **A.** The hourly instance rate
- **B.** The measured throughput
- **C.** The utilization
- **D.** The model's parameter count

---

## Question 4 — Scenario

Pod or serverless? Give the utilization estimate that decides each.

**a)** A batch pipeline running 6 hours nightly at full load.
**b)** An internal tool receiving roughly 80 requests scattered evenly across each working day.
**c)** A public API averaging 15 requests/second continuously.

---

## Question 5 — Cold start decomposition

Your serverless deployment reports:

```
container pull    60 s
weight load      120 s
engine warmup     25 s
                 ─────
total            205 s
```

The model is currently FP16 and the image uses a `devel` CUDA base.

**a)** Rank your three mitigations by expected effect.
**b)** Estimate the total after applying all three.
**c)** Which module taught you the highest-impact fix, and what was it originally taught as?

---

## Question 6 — Calculation and interpretation

Two services, each receiving **300 requests/day**, with a **5-minute idle timeout** and a
**180-second cold start**.

- **Service X:** all 300 requests arrive between 14:00 and 15:00.
- **Service Y:** requests arrive evenly, one roughly every 4.8 minutes, around the clock.

**a)** Roughly what fraction of users hits a cold start in each?
**b)** Explain the difference.
**c)** What would you change for the worse of the two?

---

## Question 7 — Short answer

A colleague benchmarks your new cloud endpoint and reports:

> *"TTFT went from 0.9 s locally to 1.3 s on the endpoint. The cloud deployment is slower at
> prefill."*

What is wrong with this conclusion?

---

## Question 8 — Judgment

For each organization, place the deployment on the spectrum and name the deciding factor.

**a)** A two-person startup, 300 requests/day, no infrastructure experience, needs to ship in a
week.
**b)** A company spending $18,000/month on a commercial API, steady high traffic, six-person
platform team.
**c)** A legal practice processing client documents under confidentiality obligations, moderate
steady volume.

---
---

# Answer Key

## Question 1

**a)**
```
tokens/hour = 1,200 × 3,600 = 4,320,000
$/M = 2.40 ÷ 4.32 = $0.556
```

**b)**
```
$0.556 ÷ 0.15 = $3.70 per million tokens
```

**c)** Because a dedicated instance serving anything less than saturating traffic idles most of the
time, and **you pay for every hour the instance exists, not the hours it works.** The 100% figure
describes a machine nobody actually has.

*Tests: LO3 — the formula and the correction.*

## Question 2

**a)** `5,000 × 350 = 1,750,000 tokens/day`

**b)** `1,750,000 ÷ 1,200 = 1,458 seconds ≈ 24.3 minutes of compute per day`

**c)** `1,458 ÷ 86,400 = 1.69% utilization`

**d)** `$0.556 ÷ 0.0169 = $32.90 per million tokens`

**e)** **Do not self-host on a dedicated instance.** The commercial API at $0.30/M is roughly
**110× cheaper** for this workload.

Better self-hosted options exist — serverless, which bills per second and is largely insensitive to
utilization, would be far more competitive. But a dedicated pod at 1.7% utilization is
indefensible on cost grounds alone.

Full marks require the recommendation and the factor. Credit for noting that serverless changes the
analysis, and for noting that non-cost factors (data residency, a required fine-tune) could still
justify self-hosting despite the arithmetic.

*Tests: LO3 — the complete build-versus-buy analysis, end to end. This is the module's central
skill.*

## Question 3 — **C. The utilization**

The hourly rate and throughput set the 100% baseline. Utilization then **divides** it, and for
typical deployments it ranges from a few percent to perhaps 40% — a swing of more than an order of
magnitude. No realistic variation in hourly rate or throughput moves the answer that much.

Question 2 demonstrates it: a base cost of $0.556 became $32.90 through utilization alone.

*Tests: LO3 — the module's key insight, stated as a comparison.*

## Question 4

**a) Pod.** Six hours of full load out of 24 is **25% utilization**, and crucially those six hours
are *saturated* — the machine is fully busy while it runs. A pod's cheaper hourly rate wins, and you
can create it before the run and destroy it after, pushing effective utilization near 100%.

**b) Serverless.** Eighty requests across a working day is negligible compute — well under 1%
utilization. A pod would idle almost continuously. **Caveat:** evenly scattered requests mean cold
starts for nearly everyone (see question 6), so pair this with a longer idle timeout or a warm pool.

**c) Pod.** Fifteen requests/second is continuous load approaching 100% utilization. Serverless
would charge a per-second premium for compute you are using every second anyway. This is the pod's
best case.

*Tests: LO2 — the choice, driven by utilization rather than hourly rate.*

## Question 5

**a) Ranked:**

1. **Quantize the weights** (120 s → ~30 s). INT4 makes the model ~4× smaller, so load time should
   fall roughly proportionally. **Saves ~90 s** — the largest single win
2. **Shrink the image** (60 s → ~25 s). Switch from `devel` to `runtime` CUDA base, clean package
   caches. Also enable platform image caching if available, which could reduce this to near zero on
   subsequent cold starts. **Saves ~35 s**
3. **Reduce engine warmup** (25 s → ~15 s). Lower the graph optimization level. **Saves ~10 s** —
   smallest, and the trade is slower steady-state inference

**b)** Roughly **70 s**, down from 205 s — about a **3× improvement**.

**c) Module 4 taught quantization**, originally as a **decode speed and memory technique**. Here it
is a cold-start fix, because weight load time scales with weight size.

This convergence is the point: three modules taught for three separate reasons all supply
mitigations for one operational problem.

*Tests: LO4 — decomposition, ranking, and recognizing the cross-module connection.*

## Question 6

**a)**

- **Service X (bursty):** 300 requests in one hour is one every 12 seconds — well inside the
  5-minute timeout. Only the **first** request finds a cold worker. Roughly **0.3%** of users
- **Service Y (spread):** one request every 4.8 minutes is just inside the 5-minute timeout — this
  is genuinely marginal. In practice, jitter means many requests arrive after the timeout expires.
  Somewhere between **30% and 100%** of users, and unpredictably so

**b)** Identical daily volume. The difference is entirely **traffic shape** — whether the gap
between requests is shorter or longer than the idle timeout. Bursty traffic keeps a worker warm for
everyone after the first; spread traffic lets it expire between nearly every request.

Service Y is also the worse case operationally because it is *marginal* — sitting right at the
timeout boundary means behaviour is erratic and hard to reason about.

**c) For Service Y:**

- **Extend the idle timeout** past the inter-request gap — 10 minutes would make it reliably warm
  and costs one extra warm interval per gap
- **Or keep a warm pool of one**, and then compare that cost against a small pod, since a
  permanently warm worker is functionally a pod

Full marks require identifying that Service Y sits at the boundary, which is what makes it
unpredictable.

*Tests: LO4 — traffic shape versus volume.*

## Question 7

**The remote measurement includes network latency and the local one does not.**

A round trip to a cloud region can be 50–200 ms before the model does anything. If the round trip
is 300 ms, the endpoint's actual prefill is around 1.0 s — comparable to local, possibly better,
since the cloud instance likely has a faster processor.

**What is missing:** the deployment region, the network round-trip time, and whether the workload
shape was identical. This is precisely the unstated-conditions error from module 5, lesson 5.1.

Credit for noting that **TPOT is a fairer remote comparison** than TTFT, since it measures gaps
between streamed tokens rather than including the initial round trip.

*Tests: LO3 and module 5's discipline — a plausible conclusion from an unfair comparison.*

## Question 8

**a) Commercial API.** Deciding factor: **no infrastructure experience and a one-week deadline.**
Three hundred requests/day is negligible volume that cannot justify any dedicated capacity, and the
team has neither the time nor the skills. Ship, learn what the traffic actually is, revisit later.

**b) Self-hosted or rented pods — worth serious investigation.** Deciding factor: **$18,000/month
at steady high traffic.** That volume means high utilization, which is where self-hosting is
efficient, and the spend is large enough to fund both hardware and the team's time. The six-person
platform team can absorb the operational load. Run the module 7 arithmetic at their actual
utilization to confirm.

**c) Self-hosted, or a private endpoint with contractual guarantees.** Deciding factor:
**confidentiality obligations, not cost.** The analysis starts with what is contractually and
legally permitted; price enters only among the options that clear that bar.

*Tests: LO1's framework — including the case where the answer is not to self-host, and the case
where cost is not the deciding factor.*


---

# Lesson 8.1 — One Pattern, Three Vocabularies

**Module 8: Cloud Deployment and Capstone** · 12 minutes · Cloud account

---

## Introduction

The final module puts your model where most production LLM systems actually live.

> **⚠️ Check your GPU quota before you start this module**
>
> Cloud accounts have per-region, per-instance-family GPU quotas, and they are frequently **zero by
> default**. Requesting an increase can take **days**.
>
> If your quota is zero and you cannot get it raised in time, there is a documented CPU fallback
> path in lesson 8.4 that completes every deliverable. But check now, not on the day.

> **💰 Expected cost for this module: $2–5.** Same discipline as modules 6 and 7 — teardown
> checklist at the end of lesson 8.4.

## The single most useful idea in this module

**All three hyperscalers implement the same five-step pattern.** Learn the pattern once, then
translate.

1. **Push the image** to a container registry — the cloud's own, authenticated
2. **Register a model** — pointing at the image and, usually, at weights in object storage
3. **Create an endpoint** — choose instance type and count; the platform runs your container behind
   a managed URL
4. **Configure autoscaling** — minimum and maximum instances, and a scaling signal
5. **Wire up monitoring** — metrics and logs to the cloud's observability service

Here is the translation table:

| Step | AWS SageMaker | GCP Vertex AI | Azure ML |
|---|---|---|---|
| Registry | ECR | Artifact Registry | ACR |
| Register | Model | Model | Registered Model |
| Endpoint | Endpoint + Endpoint Config | Endpoint + deployed Model | Online Endpoint + Deployment |
| Scale | Scaling policy | Autoscaling config | Scale settings |
| Observe | CloudWatch | Cloud Monitoring | Azure Monitor |

**Learning one cloud deeply and translating is more efficient than learning three shallowly.** This
course uses AWS SageMaker for its worked examples — chosen on install base, not merit — and the
table is how you move.

## What is genuinely different from module 7

Four things, and each is a reason someone accepts the extra work.

### IAM

Every action is permissioned. This is the **largest single source of first-deployment failures**,
and it is not incidental complexity — it is what makes a platform usable by an organization rather
than by one person with a credit card.

### Your own network

Endpoints can live inside a private network with no public exposure. For many companies this is the
actual reason they are on a hyperscaler at all, and it connects straight back to module 7's fifth
decision question: data residency frequently decides the platform before cost is consulted.

### Integration

Same identity system, same logging, same billing, same compliance boundary as everything else the
organization runs. Unglamorous and genuinely valuable.

### GPU quota

> **⚠️ The constraint that surprises teams late**
>
> You cannot simply request a GPU. Quotas are **per region and per instance family**, are often
> zero by default, and increases take time — sometimes days, occasionally longer for scarce
> hardware.
>
> A team that plans a launch, builds everything, and discovers on deployment day that they cannot
> get four GPU instances in their region has lost a week. **Check quota at the start of a project,
> not at the end.**

## IAM, as a principle

Do not memorize policy syntax. Learn what the endpoint actually needs.

An inference endpoint requires an **execution identity** that can do exactly three things:

1. **Pull the image** from the container registry
2. **Read the weights** from object storage
3. **Write logs and metrics** to the observability service

That is the complete list for a basic deployment. The principle is **least privilege** — grant
exactly those three and nothing else.

The practical advice: **when a deployment fails to start, check permissions first.** The error
messages rarely say "permission denied" clearly; they more often say the image could not be found,
or the endpoint failed to enter service, or nothing at all.

## The five steps, concretely

```bash
# 1. Push the image
aws ecr get-login-password --region eu-west-1 \
    | docker login --username AWS --password-stdin $ACCOUNT.dkr.ecr.eu-west-1.amazonaws.com

docker tag inference-server:latest $ACCOUNT.dkr.ecr.eu-west-1.amazonaws.com/inference:v1
docker push $ACCOUNT.dkr.ecr.eu-west-1.amazonaws.com/inference:v1
```

```python
# 2. Register the model
sagemaker.create_model(
    ModelName="qwen-inference",
    PrimaryContainer={
        "Image": f"{ACCOUNT}.dkr.ecr.eu-west-1.amazonaws.com/inference:v1",
        "Environment": {"MODEL_ID": "Qwen/Qwen2.5-1.5B-Instruct"},
    },
    ExecutionRoleArn=EXECUTION_ROLE,   # the three permissions
)

# 3. Create the endpoint
sagemaker.create_endpoint_config(
    EndpointConfigName="qwen-config",
    ProductionVariants=[{
        "VariantName": "primary",
        "ModelName": "qwen-inference",
        "InstanceType": "ml.g5.xlarge",
        "InitialInstanceCount": 1,
    }],
)

sagemaker.create_endpoint(
    EndpointName="qwen-endpoint",
    EndpointConfigName="qwen-config",
)
```

Steps 4 and 5 attach a scaling policy and a monitoring configuration to the endpoint that now
exists.

**The same five steps in GCP terms:** push to Artifact Registry, upload a Model, deploy it to an
Endpoint, set an autoscaling config, view it in Cloud Monitoring. **In Azure terms:** push to ACR,
create a Registered Model, create an Online Endpoint with a Deployment, set scale settings, view it
in Azure Monitor.

Different nouns. Same shape.

## A failure you will probably see

```
$ aws sagemaker describe-endpoint --endpoint-name qwen-endpoint

EndpointStatus: Failed
FailureReason: The primary container for production variant primary did not pass
               the ping health check. Please check CloudWatch logs for this endpoint.
```

That message says the container failed a health check. It does **not** say why, and there are at
least three plausible causes:

1. **The execution role cannot pull the image.** Most common. The container never started
2. **The container started but the model failed to load** — often because the role cannot read the
   weights from object storage
3. **The health check timed out** because the model takes longer to load than the platform's grace
   period allows — which is module 6's readiness problem, now in production

**The diagnostic order:** check the logs first (do they exist at all? if not, the container never
ran, so suspect cause 1). Then check whether the role has read access to the weights bucket. Then
check the health check grace period against your measured load time from module 6.

Seeing this once saves an hour of confusion.

## Practice

### 1. Translate

Given this deployment described in AWS terms, write the equivalent sequence in GCP or Azure
vocabulary:

*"Push the image to ECR, create a SageMaker Model with an execution role, create an Endpoint Config
specifying ml.g5.xlarge, create the Endpoint, attach a scaling policy, and view metrics in
CloudWatch."*

<details>
<summary>Answer (GCP)</summary>

Push the image to **Artifact Registry**, upload a **Model** to Vertex AI referencing that image with
a **service account**, create an **Endpoint**, **deploy the Model to the Endpoint** specifying a
machine type with an accelerator, set the **autoscaling configuration** (min/max replica count),
and view metrics in **Cloud Monitoring**.

Note the one structural difference: GCP folds "endpoint config" into the deploy-model step, so it
is four operations rather than five. The pattern is the same; the seams are in slightly different
places.
</details>

### 2. Diagnose permissions

Name the missing permission for each symptom:

**a)** The endpoint fails to start. There are no container logs at all.
**b)** The container starts and logs appear, but it errors while loading the model.
**c)** Everything runs and serves requests, but no metrics appear in the dashboard.

<details>
<summary>Answers</summary>

**a) Registry pull permission.** No logs means the container never ran, which means the image was
never retrieved. The execution role lacks read access to the container registry.

**b) Object storage read permission.** The container ran (hence logs) but could not fetch the
weights. Check the role's access to the specific bucket and path.

**c) Metrics/logs write permission.** The workload is fine; the identity cannot publish
observability data. Easy to miss because the service appears to work.

The pattern to notice: **where the failure occurs in the startup sequence tells you which of the
three permissions is missing.**
</details>

### 3. Plan for quota

You need four GPU instances for a launch in two weeks. What do you check today?

<details>
<summary>Answer</summary>

**Today:**

1. **Current quota** for that specific instance family in that specific region. Not your account's
   overall quota — quotas are per region and per family
2. **Submit an increase request immediately** if it is below four. This is the long-lead item, and
   requests can take days
3. **Confirm the instance family is even offered** in your target region. Not every GPU type exists
   everywhere, and quota on a type that is not available in your region is worthless
4. **Identify a fallback region or instance family** in case the request is denied or delayed

The mistake to avoid is checking quota when you are ready to deploy. By then the two weeks are
gone.
</details>

## Key takeaways

- All three clouds are the **same five steps**: push, register, endpoint, scale, observe
- The vocabulary differs; the shape does not — **learn one, translate with the table**
- **IAM is the main new complexity** and the main cause of first-deployment failure
- Least privilege for an endpoint means three permissions: **pull image, read weights, write logs**
- Where startup fails tells you which permission is missing
- **Check GPU quota early** — per region, per instance family, and increases take days

## What's next

If all three clouds are the same five steps, does the choice matter at all?

For LLM inference specifically, it does — on axes that have surprisingly little to do with the
deployment mechanics.


---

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


---

# Lesson 8.3 — Observability for Inference

**Module 8: Cloud Deployment and Capstone** · 12 minutes · Cloud account

---

## Introduction

You have deployed something. Now you need to be able to answer, at three in the morning, the
question "what is wrong with it?"

The good news: every metric that matters is one you have already been using. This lesson specializes
the four golden signals for inference, specifies the dashboard, and covers the two things people
get wrong — logging prompts, and alerting on the wrong thing.

## The four golden signals, specialized

| Signal | Generic form | For inference | First seen |
|---|---|---|---|
| **Latency** | Request duration | **TTFT and TPOT separately**, at p50/p90/p99 | Module 1 |
| **Traffic** | Requests/sec | **Requests/sec *and* tokens/sec** | Module 1 |
| **Errors** | Error rate | HTTP errors, plus timeouts, OOM, truncated generations | Module 6 |
| **Saturation** | Utilization | **GPU utilization, KV cache utilization, queue depth** | Modules 3, 5 |

Three of those rows have something specific to say.

### Why TTFT and TPOT must be separate

A single latency metric conflates prefill and decode, and they fail differently:

- **TTFT rises, TPOT steady** → prompts got longer, or requests are queueing before service starts
- **TPOT rises, TTFT steady** → the machine is contended, throttled, or sharing bandwidth with more
  sequences than before

One combined number cannot distinguish those, and **they need different responses**. Module 1
insisted on measuring them separately; this is where that pays operational dividends.

### Why both requests/sec and tokens/sec

**Requests/sec can hold perfectly steady while your load doubles.**

Users start asking for longer answers. Same request count, twice the tokens, twice the compute,
twice the cost. Your request-rate graph is flat and your GPU is on fire.

**Capacity is consumed in tokens.** Only tokens/sec reveals this.

### The inference-specific saturation metrics

- **KV cache utilization** — approaching 100% means memory capacity is limiting concurrency. This
  is module 5's bottleneck table, on a dashboard
- **Queue depth** — sustained non-zero means you are past module 5's knee. **The single best early
  warning of overload**
- **GPU utilization** — high with low throughput suggests inefficiency; low with a deep queue points
  at a memory or client bottleneck

## Logging

Log per request:

- Token counts in and out
- Latency components — TTFT and total
- Model version
- A correlation ID, so a user complaint can be traced to a specific request

> **⚠️ Prompts and completions are user data**
>
> Logging them wholesale creates a compliance liability. In many jurisdictions and under many
> customer contracts it is prohibited outright, and under others it triggers retention,
> access-control, and deletion obligations you now have to satisfy.
>
> **Log metadata by default. Log content only deliberately** — with a stated purpose, a retention
> limit, access controls, and ideally sampling rather than capturing everything.
>
> The engineering instinct is to log everything because it helps debugging. The correct instinct is
> that prompts may contain anything a user typed, including things they should not have typed.

There is a cost dimension too: log ingestion and retention are billed, and full prompt logging at
volume can make the monitoring line item substantial — which lesson 8.2's cost exercise hinted at.

## Alerting

**Alert on symptoms users feel, not on internal counters.**

Good alerts:

- p99 latency above your stated requirement, sustained
- Error rate above threshold, sustained
- Queue depth non-zero for a sustained window
- Endpoint reporting unhealthy

> **⚠️ Do not alert on GPU utilization being high**
>
> High GPU utilization is a **healthy busy server**. It is what you are paying for.
>
> An alert that fires whenever the service is working is the classic noisy alert. It trains the
> team to ignore the dashboard, and then the real alert gets ignored too.

Note the word **sustained** in every good alert above. A single slow request is noise. A p99 above
threshold for five minutes is a signal.

## The dashboard

Six panels. Build exactly these — the capstone asks for a screenshot, and specifying them makes
submissions comparable.

| # | Panel | Visualization | What normal looks like |
|---|---|---|---|
| 1 | TTFT p50/p90/p99 | Time series, three lines | Flat, p99 within ~2× of p50 |
| 2 | TPOT p50/p90/p99 | Time series, three lines | Very flat — TPOT should be stable |
| 3 | Requests/sec and tokens/sec | Time series, shared axes | Correlated; divergence is a finding |
| 4 | Error rate by type | Stacked area | Near zero |
| 5 | GPU utilization and KV cache utilization | Time series | GPU high when busy; cache below ~85% |
| 6 | Queue depth | Time series | **Zero, or briefly non-zero** |

Panel 6 is the one to look at first during an incident. Queue depth is the cleanest single
indicator that demand exceeds capacity, and it moves before latency does.

## Three incidents, read from the dashboard

### Incident 1

**TTFT climbing. TPOT flat. Queue depth rising.**

<details>
<summary>Diagnosis and action</summary>

**More traffic than capacity.**

TPOT flat means generation itself is healthy — the machine is working at its normal rate per token.
TTFT climbing with a rising queue means requests are waiting to *start*, not running slowly. That
is a queueing problem, which is a capacity problem.

**Action:** scale out. If you are already at maximum instances, that maximum is too low for current
demand.
</details>

### Incident 2

**TPOT doubled. Traffic unchanged. GPU utilization normal.**

<details>
<summary>Diagnosis and action</summary>

**Something else is contending, or the instance is throttled.**

Traffic unchanged rules out load. TPOT doubling means each token takes twice as long to produce —
this is a memory-bandwidth symptom (module 5, lesson 5.3), and bandwidth is being shared with
something.

**Action:** check whether the instance type changed during a deploy, check for a noisy neighbour on
shared infrastructure, and check whether thermal or power throttling is in play. Compare against
your module 5 baseline for this instance type — you have one, which is exactly why you built it.
</details>

### Incident 3

**Error rate rising. KV cache at 100%. Queue depth deep.**

<details>
<summary>Diagnosis and action</summary>

**Memory capacity exhausted.** The scheduler cannot allocate cache blocks for new sequences, so
requests are being rejected rather than queued indefinitely.

**Immediate action:** reduce max concurrent sequences or max model length so the server degrades
gracefully instead of erroring, or scale out.

**The real fix:** quantize. Module 4's technique frees memory that becomes KV cache that becomes
capacity — it would have prevented this.

> This is the course converging: a module 8 dashboard reading whose best answer is a module 4
> technique. That is what the modules were building toward.
</details>

## Practice

### 1. Read a dashboard

Diagnose each and prescribe an action.

**a)** Requests/sec flat all week. Tokens/sec up 90%. TPOT up 15%. Queue depth occasionally 2–3.

**b)** All latencies stable. Error rate 0.02%. GPU utilization 78%. Queue depth 0. Cache at 60%.

**c)** TTFT normal. TPOT normal. Error rate spiking to 8%. Errors are all timeouts. Queue depth 0.

<details>
<summary>Answers</summary>

**a) Users are asking for longer outputs.** Flat request rate with a 90% token increase is exactly
the case that makes tokens/sec necessary. You are approaching capacity — TPOT is up and the queue
is starting to move. **Action:** plan capacity against the token trend, not the request trend, and
scale before the queue becomes sustained.

**b) Nothing is wrong.** 78% GPU utilization is a healthy busy server. Zero queue, stable
latencies, negligible errors, cache with headroom. **Action: none.** Recognizing this and not
"optimizing" it is the skill — the same one from module 5, lesson 5.3, case 2.

**c) Something outside the serving path.** The server's own latency metrics are normal and nothing
is queued, so the model is fine. Timeouts with a healthy server point at the layer in front: a load
balancer, a network path, a client-side timeout that is too aggressive, or a downstream dependency.
**Action:** compare client-measured against server-measured latency — module 5's client/network
bottleneck signature.
</details>

### 2. Design alerts

**Requirement:** p99 under 5 seconds, 99.5% success rate.

Specify your alert conditions. Then identify which of these four proposed alerts would be noisy and
should be removed:

1. GPU utilization above 80%
2. p99 latency above 5 s for 5 consecutive minutes
3. Any single request exceeding 5 s
4. Error rate above 0.5% over a 10-minute window

<details>
<summary>Answer</summary>

**Keep 2 and 4.** Both are sustained, both map directly to the stated requirement.

**Remove 1.** High GPU utilization is a healthy busy server. This fires constantly during normal
operation and trains everyone to ignore alerts.

**Remove 3.** By definition, 1% of requests exceed your p99 target. This alert fires on every
hundredth request forever. **A p99 requirement means some requests are slow — that is what a
percentile is.**

**Add:** endpoint health check failing, and queue depth non-zero for 10+ minutes as an early
warning that fires before latency degrades.
</details>

### 3. Fix a logging policy

*"We log the full prompt and completion for every request, retained indefinitely, in the same log
group as our application logs, accessible to the whole engineering team."*

Identify the risks and propose a revision that preserves debuggability.

<details>
<summary>Answer</summary>

**Risks:**

- **Compliance.** User content retained indefinitely with no stated purpose likely violates data
  protection obligations and probably several customer contracts
- **Access.** Whole-team access to user prompts is far broader than necessary
- **Security.** Prompts contain whatever users typed — credentials, personal data, confidential
  business information
- **Cost.** Full-content logging at volume makes log ingestion a material line item

**Revision:**

- Log **metadata always**: token counts, latency components, model version, correlation ID, error
  type
- Log **content by sampling** — perhaps 0.1% of requests — with a documented debugging purpose
- Set a **short retention** on sampled content, e.g. 7 days, separate from metadata retention
- Put content in a **separate log group with restricted access**
- Provide a **redaction or opt-out** path for sensitive customers
- Ensure the correlation ID lets you trace a complaint to a request **without** needing the content
  — this is what preserves debuggability
</details>

## Key takeaways

- Four golden signals, each with an inference-specific form you already know
- **TTFT and TPOT must be tracked separately** — they indicate different problems
- **Track tokens/sec as well as requests/sec.** Capacity is consumed in tokens
- **KV cache utilization and queue depth** are the inference-specific saturation metrics
- Queue depth moves before latency does — it is your earliest warning
- **Log metadata freely, content deliberately.** Prompts are user data
- **Alert on what users feel, never on utilization alone**, and always require the condition to be
  sustained

## What's next

Deploy it, instrument it, and measure it against every number you have collected since module 1.


---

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


---

# Lesson 8.5 — The Capstone Brief

**Module 8: Cloud Deployment and Capstone** · 10 minutes

---

## Introduction

The capstone is not a new project. It is a synthesis of work you have already done, plus one clean
deployment and one page of writing.

Most of the effort is behind you: modules 1–5 produced the variant benchmarks, modules 6–8 produced
the deployment measurements and the cost table. What remains is deploying your chosen configuration
properly and explaining why you chose it.

Read this now, while you can still fix gaps.

## What is being tested

> **The capstone does not test whether you picked the option the instructor had in mind.**
>
> It tests whether your reasoning is supported by measurements you took.
>
> **Two students who choose differently can both score full marks.** A student who chooses the
> option an expert would pick, with no evidence, does not.

That framing is deliberate, and it reflects how this work actually goes. There is no universally
correct engine, quantization level, or deployment target. There is a defensible choice for a stated
situation, and the defence is the skill.

## The scenario

You are deploying an internal document-assistant for a mid-sized company.

- **Traffic:** roughly 2,000 requests per weekday, concentrated between 09:00 and 17:00 in one time
  zone. Near zero overnight and at weekends
- **Shape:** prompts average 600 tokens (retrieved document context), outputs average 250 tokens
- **Latency requirement:** p99 under 8 seconds end to end. First-token latency under 3 seconds is
  strongly preferred, because the interface streams
- **Quality requirement:** the assistant answers questions about documents and occasionally does
  small calculations from tables. Wrong numbers are worse than slow answers
- **Budget:** under $400/month, all in
- **Constraint:** documents are internal but not regulated. Cloud deployment is permitted

The scenario is constrained on purpose. It has enough detail that some options are clearly wrong
and enough ambiguity that several are defensible.

## The four deliverables

### 1. A working endpoint

Deployed to a target you choose, reachable, with monitoring attached.

**Acceptance:** a URL that answers a request, and the six-panel dashboard screenshot from lesson
8.4 showing real data.

### 2. A results table

Benchmark numbers for every variant you built in modules 1–5 and every target you deployed to in
modules 6–8.

**Acceptance:** a stated workload shape, percentiles rather than means, conditions recorded, and
the method described. This is the standard from module 5, lesson 5.1 — a skeptic should be able to
reproduce it.

### 3. A cost model

Dollars per million tokens for your chosen deployment at three utilization levels, compared against
a commercial API.

**Acceptance:** the module 7 formula applied correctly, **using your own measured throughput**, with
the utilization estimate derived from the scenario's traffic figures. Show the arithmetic.

### 4. A one-page decision memo

Which engine, which quantization, which deployment target, and why.

**Acceptance:** **every claim points at a number in your results table.**

## What "defended with numbers" looks like

Weak:

> *We chose INT4 on a serverless endpoint because it's fast and cost-effective, and quantization is
> standard practice for production deployments.*

Nothing there is checkable. It would read identically if the author had measured nothing.

Strong:

> *Recommend INT8 on a scale-to-zero endpoint with a warm minimum of one during business hours.*
>
> *INT8 rather than INT4: INT4 gave 2.9× over FP16 versus INT8's 1.8× (results table, chat shape),
> but lost 3 of 10 reasoning prompts against INT8's 1 (module 4 evaluation). The scenario states
> wrong numbers are worse than slow answers, and the assistant does arithmetic from tables. INT8's
> TPOT of 41 ms already puts a 250-token response at 10.3 seconds of decode — wait, that exceeds
> the 8-second p99 requirement, so we size up the instance rather than quantizing harder.*
>
> *Warm minimum of one: traffic is 8 hours × 5 days = 40 of 168 weekly hours, so utilization is
> ~24%. Pure scale-to-zero would give the first user each morning a 155-second cold start (measured,
> module 7 lesson 7.3), violating the 3-second TTFT preference. A warm minimum during business hours
> costs $X/month (cost model row 2) and stays inside the $400 budget.*

The second one cites specific measurements, ties them to specific requirements from the scenario,
notices a conflict and resolves it, and explains why the rejected option was rejected.

Note that it also **changes its mind mid-paragraph** when the arithmetic does not support the
initial instinct. That is not a flaw in the memo — it is the memo doing its job.

## Rubric

| Deliverable | Weight | What earns full marks |
|---|---|---|
| Working endpoint | 20% | Reachable, monitored, dashboard populated |
| Results table | 25% | Complete, correct method, stated conditions, percentiles |
| Cost model | 25% | Correct formula, own throughput, utilization derived from the scenario |
| Decision memo | 30% | Every claim traceable to a number; conflicts identified and resolved |

The memo carries the most weight because it is the thing that is hard, and the thing you will
actually do professionally.

## Check your results file now

> **⚠️ Do this before you leave this lesson**
>
> Open `results.md` and check for gaps.
>
> Reconstructing missing measurements at submission time means redoing labs — and from module 6
> onward, **re-renting GPUs**. That costs money and time you did not plan for.
>
> Specifically confirm you have: the module 1 CPU baseline, the tuned ONNX row, the vLLM row, INT8
> and INT4 rows with their quality-evaluation scores, the module 6 GPU container row, both module 7
> endpoint rows with cold-start measurements, and the module 8 production row.

If something is missing, note it now and decide whether to re-measure it or to state the gap
explicitly in your submission. **An acknowledged gap is far better than a fabricated number**, and
a memo that says "we did not measure X, so this recommendation assumes Y" is a stronger document
than one that quietly invents it.

## Course close

You started eight modules ago by running a model on a laptop and timing it with a stopwatch.

You can now measure inference properly — TTFT, TPOT, throughput, percentiles — and say what each
one tells you. You can predict whether a model fits on hardware you have not rented. You can export
a model to a portable runtime, quantize it and prove what that cost, serve it with continuous
batching, deploy it to four kinds of target, and calculate what any of it costs per million tokens.

**These skills transfer directly.** The model was 1.5 billion parameters because laptops are small.
Every technique here applies unchanged to a 70B model on serious hardware — and the arithmetic from
module 1 is exactly how you will size it. The formulas do not care how big the model is.

### What this course deliberately left out

These are the natural next questions:

- **Training and fine-tuning.** This course was entirely about running models that already exist.
  Adapting a model to your domain is a different discipline — start with LoRA and parameter-efficient
  fine-tuning. Before you do, read the case study "When Fine-Tuning Breaks: Catastrophic Forgetting
  and the Few-Shot Alternative" in the Case Studies appendix at the end of this document: a real
  fine-tuning attempt that collapsed on 10 rows of data, why it collapsed, and why few-shot prompting
  — no training at all — turned out to be the fix. It also draws the line between this course's
  quantization (shrinking a finished model to serve it) and the quantized *loading* techniques
  fine-tuning uses (fitting a model in memory to train it) — same idea, two different jobs
- **Multi-GPU and tensor parallelism.** When the model does not fit on one card, it gets split
  across several. Module 1's memory arithmetic is what tells you when you have reached this point
- **Speculative decoding.** A small model drafts several tokens, a large model verifies them in one
  pass. It attacks decode's sequential bottleneck directly — module 1, lesson 1.1's structural
  constraint — and is one of the more interesting recent developments
- **Structured output and constrained generation.** Forcing valid JSON or a specific grammar by
  restricting what the model is permitted to produce at each step
- **Multi-model routing.** Sending easy requests to a cheap model and hard ones to an expensive
  one, which is largely an economics problem built on the cost arithmetic from module 7

Each of those is a sensible next thing to read. All of them assume what you now know.

## Key takeaways

- The capstone is a **synthesis** of work already done, plus one clean deployment and a memo
- Four deliverables: **working endpoint, results table, cost model, decision memo**
- **Graded on evidence, not on which option you chose**
- Every claim in the memo must point at a number you measured
- **Check `results.md` for gaps now** — re-measuring later costs GPU rental
- An acknowledged gap beats a fabricated number


---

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


---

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

---

# Case Studies (Supplementary)

Two optional real-world case studies, referenced from lessons 7.2 and 8.5. Neither is required for
any lab, quiz, or the capstone — both reuse concepts from earlier modules on a real deployment and a
real failure.

---

# Case Study — Deploying a GGUF Model on a Hugging Face Inference Endpoint

**Supplementary reading for Module 7** (and it leans on memory arithmetic from Module 1 and
quantization from Module 4). This is not a required lab — it is a real deployment, including the
failure, kept in because the failure is the useful part.

---

## Why this is here

Module 7's labs deploy your **own custom container** — the vLLM image you built in Module 6, running
the AWQ weights from Module 4. That is the path this course teaches, because it is the one that
carries your own engine configuration to every platform in Modules 7 and 8.

It is not the only path. Lesson 7.2 also mentions deploying straight **from a model repository**,
letting the platform pick the serving container for you. This case study walks that second path
end to end, using a real (and much larger) model than the one you carry through the course — a
27-billion-parameter instruction-tuned model, distributed pre-quantized in **GGUF** format, deployed
onto a single **Nvidia A10G (24 GB VRAM)** instance using Hugging Face's built-in `llama.cpp` engine.

Two things make it worth reading even though it is optional:

- It is the same memory-fitting problem as Module 1, lesson 1.2 and Module 7, lesson 7.2's sizing
  exercise — just with different numbers and a model 18× larger than the course's.
- It includes a real out-of-memory failure and the diagnostic order that resolved it, which is the
  troubleshooting instinct this course wants you to have before you rent your own hardware.

> Model name and repository are generalized here. Substitute your own repository and `.gguf`
> filename when you try this yourself.

---

## 1. What has to fit in memory

A GGUF file's size is not the whole memory bill. Total memory on the instance has to cover:

1. **Model weights** — the quantized file itself. For this model, the `Q4_K_M` file is about
   **16.8 GB**.
2. **KV cache** — the same structure from Module 1, lesson 1.2, scaled by context length and
   concurrent requests.
3. **Runtime allocations** — `llama.cpp` metadata, compute buffers, and temporary allocations made
   while the model loads.
4. **OS overhead** — relevant whenever the model (or part of it) runs in system RAM rather than
   VRAM.

As a planning approximation:

> **📐 Formula**
>
> `required memory ≈ model file size + KV cache + runtime overhead + safety margin`

This is the same shape as the formula in `assets/lab-environments.md`'s endpoint-sizing section —
weights, plus KV cache, plus headroom. It does not change because the model got bigger.

> **⚠️ Common mistake: sizing off the advertised instance memory, not the arithmetic**
>
> "24 GB VRAM and my file is 16.8 GB" leaves the impression of comfortable headroom. It is closer
> than it looks once KV cache and runtime overhead are added — see §7.

## 2. Quantization changes which instance is even possible

| Quantization | Approximate file size | Practical implication |
|---|---:|---|
| `Q4_K_M` | 16.8 GB | Fits a 24 GB GPU with room for a modest KV cache |
| `Q5_K_M` | 19.5 GB | Fits, but leaves much less VRAM for context |
| `Q8_0` | 29 GB | Does **not** fit a 24 GB GPU at all |

This is Module 4's lesson arriving with a hardware constraint attached: `Q8_0` is not "slower" on
this instance, it is **impossible** on this instance. The choice between quantization levels was a
quality-versus-speed trade-off in Module 4, lesson 4.4; here it is a does-it-load-at-all question.

`Q4_K_M` is the correct starting point for a 24 GB GPU. A larger quantization does not automatically
buy a noticeable quality improvement for a given workload — test with representative prompts, per
Module 4's evaluation discipline, before paying for larger hardware to run a bigger quant.

## 3. Creating the endpoint (the model-repository path)

This is the path lesson 7.2 describes as "point it at a repository and let the platform pick a
serving container."

1. **Hugging Face → Inference Endpoints → Create new endpoint.**
2. Choose the model repository containing the GGUF files.
3. Select the specific GGUF file — here, the `Q4_K_M` variant.
4. Hugging Face detects the GGUF format and selects the `llama.cpp` engine automatically. You are
   not choosing a serving engine the way Module 6 has you choose vLLM; the platform chose it for you,
   which is exactly the "less control, less setup" trade lesson 7.1 frames as the spectrum's defining
   axis.
5. Select **Nvidia A10G — 1 GPU, 24 GB VRAM**.
6. Start conservative, the same instinct as Module 6's readiness discipline — get it running reliably
   before pushing it:

   ```text
   Maximum concurrent requests: 1
   Maximum tokens per request: 2048
   ```

7. Create the endpoint and watch the **Logs** tab until status reads **Running** — the same
   Initializing → Running transition lesson 7.2 has you time.

Once it is stable, raise the token limit to `4096` and test again. **Change one setting at a time**,
so a regression has an obvious cause.

## 4. The GPU-layers setting you probably should not touch

`llama.cpp` exposes an environment variable, `LLAMA_ARG_N_GPU_LAYERS`, controlling how many model
layers it offloads to GPU versus running on CPU.

- On a **CPU-only** instance, setting it to a large number (e.g. `9999`) does nothing useful —
  there is no GPU to offload to, and `llama.cpp` falls back to system RAM. This is the same silent
  fallback Module 6, lesson 6.3 warns about for `torch.cuda.is_available()`: nothing crashes, it is
  just quietly slower.
- On a **GPU** instance, full offloading is what makes the deployment fast, by moving weight reads
  off system RAM and onto VRAM bandwidth — the same memory-bandwidth argument from Module 4, lesson
  4.1.
- On Hugging Face's managed `llama.cpp` endpoints specifically, **this variable is reserved and
  managed by the platform**. You normally do not set it yourself — the platform sets it based on the
  instance you chose.

## 5. Testing the endpoint

Hugging Face's `llama.cpp` endpoints expose an **OpenAI-compatible** `/v1/chat/completions` route —
the same compatibility point Module 3 introduced and Module 7's cost-benchmarking harness depends on.

```bash
curl "https://YOUR-ENDPOINT-URL/v1/chat/completions" \
  -H "Authorization: Bearer YOUR_HF_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "your-model-Q4_K_M.gguf",
    "messages": [
      {"role": "user", "content": "Explain what Redis is in two sentences."}
    ],
    "max_tokens": 200,
    "temperature": 0.7
  }'
```

> **⚠️ Never commit a token.** Keep `YOUR_HF_TOKEN` in a secret store or environment variable, the
> same rule Module 6, lesson 6.2 gives for anything baked into a container image — a token in
> version control is just as permanent as a secret baked into a layer.

## 6. Reading an OOM failure

The first deployment attempt at a higher token limit produced this, in order:

```text
OOMKilled
exit code 137
no usable GPU found
```

What each one means:

- **Exit code 137** — the operating system forcibly killed the process, almost always because it
  exceeded a memory limit. This is the container equivalent of the memory-capacity failure mode in
  Module 5, lesson 5.3's bottleneck table.
- **No usable GPU found** — GPU-layer settings were ignored because no GPU was actually available to
  the process at that moment; the model ran (and failed) in system RAM instead.
- An OOM **during loading** — before any request was served — means the model plus its loading-time
  allocations did not fit at all. This is not something request-time tuning (lower `max_tokens`,
  lower concurrency) can fix, because the failure happens before a request is ever served.

**Diagnostic order that resolved it** — cheapest and most likely first:

1. Confirm the endpoint actually has a GPU attached (not a CPU tier by mistake).
2. Reduce maximum context / tokens per request.
3. Hold concurrent requests at `1` while validating the deployment.
4. Drop to a smaller quantization (`Q4_K_M` rather than `Q5_K_M` or `Q8_0`).
5. Only then, move to hardware with more VRAM.

That ordering matters. It is the same principle as Module 5's "measure, then attack the largest
component first" and Module 7, lesson 7.3's cold-start triage: **cheap, reversible checks before
paying for bigger hardware.**

## 7. A practical sizing rule

For a first deployment, keep model weights alone under roughly **70–75% of available VRAM** — the
rest has to cover KV cache, runtime overhead, and a safety margin. It is a planning heuristic, not a
guarantee; model architecture, context length, and concurrency all move the real number.

For this deployment:

```text
16.8 GB weights / 24 GB VRAM ≈ 70%
```

That makes the A10G a reasonable choice for `Q4_K_M` at low concurrency and a modest context — and
explains why the same GPU cannot also run the 29 GB `Q8_0` file. There is no headroom left to spend.

## Key takeaways

- The memory-fitting formula from Module 1 does not change for a bigger model — only the numbers do
- Quantization level here decides **whether the model loads at all**, not just how fast it runs
- Deploying from a model repository (rather than a custom container) hands the engine choice to the
  platform — less setup, less control, same trade-off lesson 7.1 names
- `LLAMA_ARG_N_GPU_LAYERS` matters conceptually, but Hugging Face's managed `llama.cpp` endpoints set
  it for you
- **Exit code 137 and "no usable GPU found" are the two log lines that tell you an OOM is a memory
  problem, not a code bug**
- An OOM during loading needs a smaller model or bigger hardware — request-time tuning cannot fix it
- Keep weights under ~70–75% of VRAM on a first deployment, and leave the rest for cache and
  overhead

## References

- [Hugging Face `llama.cpp` endpoint guide](https://huggingface.co/docs/inference-endpoints/en/guides/llamacpp_container)

---

# Case Study — When Fine-Tuning Breaks: Catastrophic Forgetting and the Few-Shot Alternative

**Supplementary reading for Module 8, lesson 8.5** ("What this course deliberately left out"). This
course is entirely about inference — running a model that already exists. Training and fine-tuning
are named there as a deliberate boundary, not an oversight. This case study is why that boundary is
worth respecting until you have the data to justify crossing it.

---

## Why this is here

Lesson 8.5 points at fine-tuning as a natural next question and suggests starting with LoRA. It does
not show what happens when fine-tuning is attempted with too little data, because that is a training
problem, not an inference one — outside this course's scope.

It is included here anyway because the failure mode is common, the fix that worked did not involve
training at all, and two of the underlying mechanics — memory-efficient loading and precision — are
things this course already taught you, applied to a different problem.

## 1. The starting problem: junk output

An engineer fine-tuned an instruction-tuned 8-billion-parameter model (the "Qwen 8B" family) on a
custom dataset of **10 rows**, hoping to adjust its tone and format for a narrow task.

**Symptom:** the fine-tuned model produced nonsensical output — stray mathematical symbols
(`\frac`, `\times`, `\textcup`) and repetitive strings — instead of coherent sentences.

**Cause: catastrophic forgetting.**

> **Catastrophic forgetting** is what happens when fine-tuning on a very small, narrow dataset lets
> gradient descent overwrite the general-purpose knowledge already encoded in the model's weights,
> in order to fit the few examples it was shown. The model does not learn the narrow task *in
> addition to* everything else it knew — it partially unlearns everything else, because ten rows of
> gradient signal is a large, repeated push in one direction with nothing to counterbalance it.

A large pretrained model's weights encode general language ability across an enormous amount of
prior training. Ten rows of fine-tuning data, run over enough steps to have any effect, is a strong
and narrow signal relative to that — strong enough to distort the weights without providing enough
breadth to relearn general coherence around the change.

## 2. What was tried, and why each attempt fell short

| Strategy | Goal | Result | Why |
|---|---|---|---|
| **Lower the learning rate** | Slow down how fast weights change | Improved, but still incoherent | Even at a very small learning rate (`5e-6`), 10 rows do not provide enough signal to stabilize training — a smaller step in the wrong direction is still the wrong direction |
| **Lower the LoRA rank** (`r=4`) | Update fewer parameters | More stable, but poor quality | A lower rank limits how much the model's behavior *can* change, which reduces collapse — but it does not fix the underlying lack of data, so quality suffers instead |
| **Disable `<think>` template blocks** | Remove a source of template confusion | Better formatting, same core problem | The base model's chat template reserves space for a "thinking" step. Without enough examples to teach the model how to fill or skip that space, it got stuck looping inside it |
| **Force a single-GPU `device_map`** | Fix an out-of-memory crash | **This one worked** | See below |

**On the `device_map` fix specifically:** the 8B model needs roughly 5.5 GB of VRAM in 4-bit
precision — comfortably small. But PyTorch's automatic device mapping (`device_map="auto"`) was
splitting the model unpredictably across CPU and GPU, which produced an out-of-memory crash despite
the model easily fitting on a single GPU on its own. Pinning it explicitly to one device —
`device_map={"": 0}` — removed the ambiguity and let the load succeed. This did not fix the
catastrophic-forgetting problem; it fixed a separate, earlier crash that was blocking any training
run at all.

None of the first three rows fixed the actual problem. They made a broken approach slightly less
broken. That is the tell that the approach itself — fine-tuning on 10 rows — was the wrong tool, not
that it needed one more adjustment.

## 3. The fix that actually worked: few-shot prompting

Instead of permanently changing the model's weights (fine-tuning), the working solution supplied the
same 2–3 high-quality examples **inside the prompt, at request time** — a technique called few-shot
prompting.

**Why it worked, and why that is not a coincidence:**

- **Zero risk of collapse.** The base weights never change, so there is nothing to catastrophically
  forget.
- **In-context learning.** Large language models are demonstrably good at inferring a task's tone
  and format from a small number of examples shown in the prompt itself, without any weight update.
- **No training overhead.** No gradient computation, no training infrastructure, no risk of a bad
  run damaging a checkpoint you have to discard.

This is the same trade-off Module 4's post-training-quantization-versus-QAT discussion makes from a
different angle (lesson 4.3): the heavier, training-based approach is not automatically the better
one. Here, the lighter, inference-time approach was not just cheaper — it was the one that actually
worked, because the dataset was too small to support the heavier approach at all.

## 4. Lessons worth carrying forward

- **Dataset size is not a detail — it decides whether fine-tuning is viable at all.** As a rough
  rule of thumb, stable fine-tuning wants somewhere in the range of **500–1,000** diverse examples.
  Below roughly 100, few-shot prompting is usually the better tool, not a fallback.
- **Padding direction matters, and it is different in the two directions you'd expect.** Use
  `padding_side='right'` during training and `padding_side='left'` during generation. This is not
  arbitrary: during training, the loss on padding positions is masked out, so right-padding does not
  disturb it. During generation with a decoder-only model, the *next* token is always predicted from
  the *last* position in the sequence — left-padding keeps the real content anchored at the end, so
  the model is always predicting from real tokens rather than from padding.
- **4-bit quantized loading (`BitsAndBytesConfig`) is a training-time memory tool, not the same
  thing as Module 4's quantization.** It exists to let a model *fit in memory to be fine-tuned* on
  consumer or free-tier GPUs (this is the mechanism behind QLoRA). Module 4's GPTQ, AWQ, and GGUF
  workflows quantize an already-trained model to make **inference** smaller and faster. Same
  underlying idea — fewer bits per weight — applied to solve two different problems at two different
  points in a model's life.

## How this connects back to the course

- **The scope boundary in lesson 8.5 is not arbitrary.** Fine-tuning is a legitimately different
  discipline with its own failure modes, its own data requirements, and its own debugging process —
  this case study is one example of that process, and none of it looks like the inference work this
  course teaches.
- **Before reaching for fine-tuning on a new problem, ask whether few-shot prompting solves it
  first.** It is cheaper, safer, and — with a small dataset — frequently more effective, not just
  more convenient.
- **Quantization is one idea used for two different jobs.** Recognizing which job you are doing
  (fit a model to train it, versus shrink a finished model to serve it) determines which tool
  (`BitsAndBytesConfig` versus GPTQ/AWQ/GGUF) is the right one to reach for.

---

# Case Study — Choosing a Serving Engine: Ollama vs. vLLM vs. SGLang

**Supplementary reading for Module 3** (and it feeds directly into Module 7's engine-choice
outcome). This is not a required lab — Module 3 already teaches vLLM in the depth this course
needs. This case study places vLLM next to the two engines it did not have room to cover, so the
choice in the capstone's decision memo is an informed one rather than a default.

## Why this is here

Module 3 taught you **one** serving engine — vLLM — in real depth: continuous batching, and
PagedAttention with prefix sharing. That was the right choice for a single course to go deep on.
It is not the only engine in production use, and the capstone (Module 8) asks you to *justify*
an engine choice with numbers, which is hard to do honestly if vLLM is the only engine you have
ever heard of.

Three engines, three different jobs:

| | **Ollama** | **vLLM** | **SGLang** |
|---|---|---|---|
| Built for | One local user | Many concurrent users, max throughput | Many concurrent users, structured/agentic workloads |
| Admits work via | A FIFO queue | A continuous-batching scheduler (Module 3, lesson 3.2) | A prefix-aware scheduler |
| Memory trick | None needed — one request at a time | PagedAttention (Module 3, lesson 3.3) | RadixAttention — a prefix-sharing cache |
| Typical model form | Pre-quantized GGUF (Module 4) | Full-precision or AWQ/GPTQ weights | Full-precision or quantized weights |
| Best for | Local dev, zero-setup model pulls, laptop hardware | High-traffic serving, thousands of requests | AI agents, tool loops, multi-turn chat, JSON/regex-constrained output |

The rest of this case study walks each column, connecting back to what Module 3 already gave
you.

## 1. Ollama — the local-user case Module 3 skipped on purpose

Module 3 opens by asking "fifty requests arrive at once — what do you do?" because that is the
problem vLLM solves. Ollama is what you reach for when that question does not apply: **one
person, one request at a time, on their own machine.**

Its pipeline is deliberately simple:

```
local user → FIFO queue (OpenAI-compatible API) → pre-quantized GGUF model → response
```

- **FIFO queue, not a scheduler.** Ollama does not need continuous batching (lesson 3.2) because
  there is usually nothing to batch — a single interactive user issuing one request at a time. A
  first-in-first-out queue is enough.
- **Pre-quantized GGUF, running fully on your machine.** This is the same GGUF format from Module
  4, lesson 4.4 — the CPU-friendly, `llama.cpp`-family quantization. Ollama's whole value
  proposition is `ollama pull <model>` and it just runs, no CUDA, no separate export step.
- **OpenAI-compatible API.** The same compatibility point Module 3, lesson 3.4 makes about vLLM —
  existing clients and SDKs work against it unchanged, just with a different base URL.

**Where it fits on the spectrum:** local development, prototyping a prompt or an integration
before it needs to serve anyone else, and laptop-scale hardware where there is no GPU to
schedule around. It is not designed to serve concurrent users well — there is no PagedAttention,
no continuous batching, because the problem those solve (many requests competing for one GPU)
does not exist in Ollama's target use case.

> **Connects to Module 4.** The GGUF weights you already produced in lesson 4.4 for CPU serving
> are the same artifact Ollama consumes. If your capstone scenario (Module 8) describes a single
> internal user rather than production traffic, Ollama serving your Module 4 GGUF file is a
> legitimate answer — and a much simpler one than standing up vLLM.

## 2. vLLM — what Module 3 already gave you

No new material here — this row is a summary, so the comparison table means something.

```
concurrent users → continuous batching → PagedAttention (prefix cache) → response
```

Continuous batching keeps the running batch full as requests finish (lesson 3.2). PagedAttention
allocates KV cache in fixed-size blocks on demand instead of reserving worst-case space per slot,
and — the detail worth re-reading before section 3 — **identical blocks can be shared across
requests with a common prefix** (lesson 3.3, "Prefix sharing"). vLLM already does prefix caching.
SGLang's contribution is making that the scheduler's central organizing idea, not a side effect
of the memory allocator.

**Best for:** high-traffic serving, maximizing GPU utilization, workloads measured in thousands
of requests — exactly what Module 3's concurrency sweep (lesson 3.4) demonstrated.

## 3. SGLang — pushing prefix sharing from a memory trick to a scheduling strategy

SGLang's pipeline looks structurally like vLLM's, with one piece swapped:

```
concurrent users → prefix-aware scheduler → RadixAttention cache (reuses shared prefixes) → response
```

> **RadixAttention**, in the terms Module 3 already gave you: vLLM's prefix sharing (lesson 3.3)
> reuses matching KV blocks *when a new request happens to share a prefix already in memory*. It
> is opportunistic. RadixAttention makes that the scheduler's primary structure — cached prefixes
> are organized in a radix tree (the same trie-like structure `pip` and `npm` dependency resolvers
> use for prefix lookups), so the scheduler can actively **route** a new request toward whichever
> cached prefix it matches best, and evict the least-recently-used branches when memory is tight.
> The underlying idea — identical prompt tokens produce identical keys and values, so do not
> recompute them — is exactly lesson 3.3's argument. SGLang generalizes it into the scheduler's
> main job rather than a bonus.

**Why this matters for a different traffic shape than Module 3's lab.** The concurrency sweep in
lesson 3.4 used chat requests with independent prompts and varied output lengths — a good
workload for showing off continuous batching, but each request's prefix was mostly unique. Two
workload shapes stress prefix reuse much harder than that:

- **AI agents and tool loops.** An agent re-sends its entire growing history — system prompt,
  every prior tool call and result — on every step. Nearly the whole prompt is a repeat of the
  previous request, growing by a little each time.
- **Multi-turn chat.** Each new turn resends the conversation so far. Same shape, same repeat.

For workloads like these, how well an engine reuses prefixes matters as much as how well it
batches — which is a claim you can test, not just take on faith: `assets/workload-fixture.json`
already has varied output lengths for the continuous-batching story; a fixture with **repeated,
growing prefixes** (an agent trace, or a multi-turn conversation) would exercise this column
instead, and would be a legitimate extension of the Module 5 benchmarking work if you want to
measure it yourself.

- **Structured output.** SGLang also has native support for constraining output to a JSON schema
  or a regex, useful when a downstream system parses the model's output and cannot tolerate
  malformed JSON.

**Best for:** AI agents and tool loops, multi-turn chat with long shared history, and
structured/constrained output — the columns where its scheduler earns its keep.

## 4. So which one do you actually pick?

The three columns map onto three different questions, not a ranking:

1. **Is there one user or many?** One user, local, no GPU required → Ollama. Many concurrent
   users → vLLM or SGLang.
2. **If many users, what does their traffic look like?** Independent requests at high volume,
   throughput is the goal → vLLM, exactly as Module 3 taught it. Requests that share a large,
   growing prefix — agents, tool loops, long multi-turn conversations — → SGLang, where
   RadixAttention's prefix-first scheduling pays off more than raw PagedAttention.
3. **Does a downstream system require constrained output** (a JSON schema, a regex)? That tilts
   further toward SGLang, which supports this natively.

This is the same discipline Module 3, lesson 3.4's Exercise A4 already asked of you — "which
settings would you deploy for an interactive chat product, and which for an overnight batch job"
— one level up. There, the question was *how to configure* one engine for a workload. Here it is
*which engine* fits a workload, before any configuration happens at all.

> **For the capstone (Module 8).** Your decision memo already has to justify an engine,
> quantization, and deployment target with your own measurements. If your assigned scenario
> describes agentic or multi-turn traffic, "I chose vLLM because that is what Module 3 taught"
> is not, by itself, evidence — the memo's rubric wants a reason tied to your traffic shape. This
> case study is what lets you write "I considered SGLang for its prefix-aware scheduling given
> this traffic's repeated-prefix shape, and chose vLLM anyway because \_\_\_" — or the reverse —
> instead of not knowing the alternative existed.

## Key takeaways

- Ollama, vLLM, and SGLang all speak an OpenAI-compatible API (Module 3, lesson 3.4's
  compatibility point), but they are optimized for different problems, not different points on
  the same scale
- **Ollama** targets a single local user on a GGUF model (Module 4) with a simple FIFO queue — no
  batching, no PagedAttention, because there is nothing to schedule around
- **vLLM** (Module 3) targets high-throughput concurrent serving via continuous batching and
  PagedAttention, including opportunistic prefix sharing
- **SGLang** targets the same concurrent-serving problem but organizes its scheduler around
  RadixAttention — a prefix-sharing cache structured as a radix tree — which pays off most for
  agents, tool loops, and multi-turn chat, and it adds native structured-output support
- Engine choice is a traffic-shape question, not a quality ranking — and the capstone's decision
  memo should show that reasoning, not just a default to the engine the course happened to build
  a lab around

## References

- [Ollama documentation](https://ollama.com)
- [SGLang documentation](https://docs.sglang.ai)
- [vLLM documentation](https://docs.vllm.ai) — already your primary reference from Module 3
