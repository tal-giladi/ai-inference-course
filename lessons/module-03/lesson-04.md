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
