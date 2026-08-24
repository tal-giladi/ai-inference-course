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
