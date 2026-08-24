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
