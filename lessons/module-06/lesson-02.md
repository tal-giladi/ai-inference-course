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
