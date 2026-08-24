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
