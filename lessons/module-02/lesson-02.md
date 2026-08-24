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
