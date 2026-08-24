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
