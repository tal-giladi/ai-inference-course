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
