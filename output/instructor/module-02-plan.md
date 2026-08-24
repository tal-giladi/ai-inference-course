# Module 2 — ONNX Runtime

**Module plan — Phase 2 (Module Architecture)**

**Duration:** 45 minutes | **Hardware:** CPU only, no spend | **Prerequisites:** Module 1

---

## Module Purpose

Module 1 left students with a slow baseline and a clear diagnosis. This module delivers the first
real speedup, and it does so without new hardware — by separating the model from the framework
that trained it.

The deeper lesson is conceptual: **a model is a computation graph, and the thing that executes
that graph is a separate, replaceable choice.** PyTorch is a research framework that happens to be
able to run inference. ONNX Runtime is an inference engine that has never trained anything. Once
students internalize that split, module 3 (a different engine again) and module 6 (packaging an
engine) stop being new ideas and become variations on one they already have.

## Module Learning Objectives

Carried from `course-outline.md`. After this module a student can:

- **LO1** — Export a Hugging Face transformer model to the ONNX format and validate that the
  exported graph produces the same outputs as the original.
- **LO2** — Select and configure an ONNX Runtime execution provider appropriate to their hardware.
- **LO3** — Tune an inference session — threading, graph optimization level, and I/O binding — and
  measure the effect of each change.
- **LO4** — Decide when ONNX Runtime is the right choice for a workload and when it is not.

## Lesson Sequence

| # | Lesson | Time | Serves | Depends on |
|---|--------|------|--------|-----------|
| 2.1 | A Model Is a Graph | 10 min | LO1 (concept half) | Module 1 |
| 2.2 | Execution Providers | 10 min | LO2 | 2.1 |
| 2.3 | Export and Verify | 12 min | LO1 | 2.1, 2.2 |
| 2.4 | Lab — Export and Tune | 13 min | LO3, LO4 | all |
| | **Total** | **45 min** | | |

Lesson 2.3 is where students first touch the export toolchain, and it is the most likely place
for the module to break on someone's machine — it depends on package versions in a way the rest
of the course does not. Phase 3 must supply pinned versions and a known-good fallback.

---

## Lesson 2.1 — A Model Is a Graph

**Time:** 10 minutes | **Objective:** supports LO1

### Concept

Open by naming the thing students have been doing without noticing: when they ran the model in
module 1, PyTorch was interpreting Python — reading their model's `forward()` method line by
line, dispatching each operation as it went, every single time a token was generated. That
interpretation is convenient during research, when the model changes daily. It is pure overhead
when the model is frozen and running a million times.

**ONNX is a file format that describes a computation graph.** Not a runtime, not a library — a
description. It says: here are the operations, here is how data flows between them, here are the
constant weights. Nothing about who executes it or on what.

**ONNX Runtime is a separate thing**: an engine that loads such a graph and executes it fast. The
naming collision confuses people constantly, so make the split explicit and repeat it.

Why the separation buys speed:

- **The graph is known ahead of time.** The engine can inspect the whole computation before
  running any of it, and rewrite it. PyTorch in eager mode sees one operation at a time.
- **Optimizations become possible.** Adjacent operations fuse into one. Constants fold. Dead
  branches get removed. Memory buffers get reused instead of reallocated.
- **The Python interpreter leaves the loop.** Execution happens in compiled code.

**Misconception to kill:** ONNX is not a compression format and does not change the model's
mathematics. The exported graph computes the same function. Any output difference beyond
floating-point noise is a bug, not a trade-off — which is exactly why lesson 2.3 verifies parity
before celebrating a speedup.

### Example

Walk a tiny concrete graph — three operations, `MatMul → Add → Relu` — and show the fused version
the optimizer produces. Draw both. Then name the real fusion that matters for transformers:
attention and the surrounding normalization collapse into single fused kernels, which removes
dozens of separate memory round-trips per layer.

Tie it straight back to module 1: decode is memory-bandwidth-bound. Every fused operation is one
fewer trip to memory. This is why graph optimization helps decode specifically, and it is the
same lever quantization pulls harder in module 4.

### Practice

Conceptual sorting exercise. Give six characteristics and ask which favour eager PyTorch and
which favour an exported graph:

1. The model architecture changes every few days *(eager)*
2. The model is frozen and serves production traffic *(graph)*
3. You need to set a breakpoint inside `forward()` *(eager)*
4. You are deploying to a machine with no Python *(graph)*
5. Control flow depends on tensor values at runtime *(eager — and flag this, it is the export
   failure mode lesson 2.3 hits)*
6. You need the same model on a laptop, a phone, and a server *(graph)*

### Summary

- ONNX is a portable description of a computation graph; ONNX Runtime is one engine that executes
  such graphs
- Knowing the whole graph in advance enables fusion, constant folding, and buffer reuse
- Exported graphs compute identical mathematics — a parity check is non-negotiable
- Frozen models favour graphs; changing models favour eager frameworks

**Hook to 2.2:** A graph says what to compute, never on what. So when ONNX Runtime loads your
graph on a laptop with an Intel CPU, an M-series Mac, or an NVIDIA GPU, something has to decide
how each operation actually runs. That something is a plugin, and choosing the right one is most
of the performance.

---

## Lesson 2.2 — Execution Providers

**Time:** 10 minutes | **Objective:** LO2

### Concept

> An **execution provider** is a pluggable backend that knows how to run graph operations on one
> kind of hardware.

ONNX Runtime ships several: CPU (always available, the fallback), CUDA (NVIDIA), TensorRT
(NVIDIA, aggressive ahead-of-time optimization), DirectML (any DirectX 12 GPU on Windows), CoreML
(Apple), and others. You supply an ordered preference list; the runtime assigns each operation to
the first provider in your list that can handle it.

**The partitioning consequence, which is the whole lesson.** Providers do not all support every
operation. The runtime splits the graph into subgraphs by provider, and every boundary between
two providers means copying tensors across a device boundary. A graph that lands 95% on the GPU
and 5% on the CPU can be *slower* than one running entirely on the CPU, because the five percent
is scattered through the middle and each fragment costs two transfers.

So the practical rule: check how your graph actually got partitioned, rather than assuming that
naming a fast provider made it fast. Phase 3 must show the logging that reveals this — a student
who cannot see the partition cannot debug it.

**Choosing one:** NVIDIA GPU → CUDA, or TensorRT if the extra build time pays back. Windows with
any GPU → DirectML. Apple Silicon → CoreML, with the caveat that transformer operator coverage is
uneven and CPU sometimes wins. No GPU → CPU, which is the entire premise of this module's lab and
is genuinely competitive for a 1.5B model.

### Example

Show the provider list being set, then show real partition log output for the exported model,
reading it aloud: this many nodes here, this many there, these operators fell back and why. Then
the cautionary case — a graph with a handful of unsupported operators sprinkled through it,
producing many small subgraphs and a net slowdown. Name the fix: get the operator supported,
replace it during export, or accept a single-provider run.

### Practice

Four hardware descriptions; students pick a provider order and justify it in one sentence:

1. A Windows laptop with integrated graphics
2. A Linux server with an A100
3. An M2 MacBook Air
4. A cloud VM with 16 vCPUs and no GPU

Then a diagnostic question: *you set CUDA first and got a 20% slowdown versus CPU. Name two
plausible causes.* Model answer: heavy partitioning with transfer overhead dominating, or a model
small enough that per-call GPU launch overhead exceeds the compute saved. Both are real, both are
common at 1.5B scale, and both are checkable in the partition log.

### Summary

- Execution providers are hardware backends; you give an ordered preference list
- Unsupported operators cause partitioning, and every partition boundary costs a device transfer
- Naming a faster provider does not guarantee a faster run — verify the partition
- CPU is a legitimate, competitive choice for small models

**Hook to 2.3:** You know what a graph is and who runs it. Now produce one — and the export is
where the theory meets the two things that reliably break.

---

## Lesson 2.3 — Export and Verify

**Time:** 12 minutes | **Objective:** LO1

### Concept

Export traces the model: run a sample input through it, record every operation, emit the graph.
That mechanism explains both failure modes students will hit.

**Dynamic shapes.** Tracing sees one specific input — say 128 tokens. Unless you declare which
dimensions are allowed to vary, the exported graph is frozen at that size and rejects a
512-token prompt. For a language model, batch and sequence length must both be declared dynamic.
Getting this wrong produces a graph that works perfectly in testing and fails on the second real
request.

**Unsupported operators.** ONNX defines a fixed operator set, versioned by *opset*. A model using
something outside it fails to export. Remedies in escalating order: raise the opset version,
update the exporter, or replace the operation. Say plainly that for mainstream transformer
architectures this is now rare — but it is the reason exports fail with an inscrutable error when
it does happen.

**Then the part people skip: verification.** A successful export is not a correct export. Run the
same input through both the original and the exported model and compare outputs numerically.

Set the standard explicitly: differences up to roughly `1e-3` are ordinary floating-point
divergence from reordered operations. Larger differences mean something is wrong — most often a
shape declared static that should be dynamic, or a precision change introduced during export.
Give students the actual comparison code and a stated tolerance so "close enough" is a threshold
rather than a feeling.

### Example

A complete export using Optimum, start to finish: the command, the files it produces, what each
one is (the graph, the external weight data, the tokenizer config), and why the weights are a
separate file at all — the graph format has a size limit that model weights blow straight
through.

Then the parity check as runnable code: same prompt, both models, greedy decoding, compare logits
with `np.allclose` at a stated tolerance, print max absolute difference. Show a passing run and,
briefly, what a failing one looks like.

### Practice

Guided, since this is the fragile step:

1. Export Qwen2.5-1.5B to ONNX with dynamic batch and sequence axes
2. Inspect the output directory and identify every file produced
3. Run the parity check at 128 tokens; record the max absolute difference
4. Re-run parity at 512 tokens — a length never seen during export. **This is the exercise that
   proves the dynamic axes were declared correctly.** If step 1 was done wrong, this is where it
   surfaces, and that is the intended lesson

### Summary

- Export works by tracing, which is why it captures shapes and can miss operations
- Declare batch and sequence dimensions dynamic, or the graph only accepts one input size
- Weights live outside the graph file because of a format size limit
- Always verify parity, at a stated numerical tolerance, at a length you did not export with

**Hook to 2.4:** The graph is exported and proven correct. It is also not yet tuned — ONNX Runtime
has knobs that change throughput by large factors, and the right settings depend on the machine
in front of you, not on a blog post.

---

## Lesson 2.4 — Lab: Export and Tune

**Time:** 13 minutes | **Objectives:** LO3, LO4

### Concept

Three knobs, each in two sentences, then to the terminal:

- **Graph optimization level** — how aggressively the runtime rewrites the graph at load time.
  Higher levels fuse more and load slower. Level 3 ("all") is the usual answer; the trade is
  startup time, which matters again in module 7 when cold starts cost money.
- **Thread counts** — `intra_op` threads split a single operation across cores; `inter_op`
  threads run independent operations concurrently. More is not monotonically better, and the
  reason is worth one sentence: past a point, coordination and memory contention cost more than
  the added parallelism returns. Transformer graphs are mostly sequential, so `inter_op` rarely
  helps them.
- **I/O binding** — pre-allocating input and output buffers so the runtime stops copying data in
  and out on every call. Minor on CPU, significant on GPU.

### Example

An annotated session-creation snippet setting all three, with a comment on each explaining what
it does and what it costs. Reused verbatim in module 6's container.

### Practice

Four exercises, each adding a row to `results.md`.

**1 — The headline number.** Run the module 1 benchmark script, unchanged, against the ONNX model.
Same prompt, same output length, same warmup discipline. Record TTFT, TPOT, tokens/sec beside the
PyTorch baseline.

Set expectations honestly in the lesson text: on CPU, expect a meaningful improvement, commonly
in the range of 1.3–2x on decode, occasionally more. **Do not promise a specific multiple** —
it depends on the student's hardware, and a student who was promised 3x and got 1.4x will
conclude they did it wrong. Frame the exercise as measuring the gain, not confirming it.

**2 — Thread sweep.** Fix everything else. Run with `intra_op` threads at 1, 2, 4, and physical
core count. Chart tokens/sec against thread count. *Expected finding: it rises, then flattens,
and often declines past the physical core count.* Ask for one sentence on why — and specifically
whether their peak was at the physical or the logical core count, since hyperthreading usually
does not help here.

**3 — Optimization level.** Run at level 0 (disabled) and level 3 (all). Record both load time and
tokens/sec. *Expected: level 3 loads slower and runs faster.* Ask which they would choose for a
server that starts once and runs for a week, versus a serverless function that cold-starts on
every request. There is no single right answer, and module 7 returns to this exact trade with a
price attached.

**4 — Best configuration.** Combine the winners from 2 and 3, re-measure, and record the final
tuned ONNX number. This is the module's deliverable row.

### The LO4 discussion — when to use ONNX Runtime, and when not

Close the module with a short, direct verdict section rather than burying this in prose:

**ONNX Runtime is a strong choice when** you are serving on CPU; you are on non-NVIDIA hardware
(Apple, AMD, Windows integrated graphics); you are deploying to edge, mobile, or embedded
targets; your model is small; your workload is prefill-heavy — classification, embedding,
reranking; or you need one artifact that runs in several places.

**Reach for something else when** you are serving a large model on NVIDIA GPUs at high
concurrency; you need continuous batching across many simultaneous users; or you want
PagedAttention-style KV cache management. Those are exactly module 3's subject, and the honest
framing is that these are different tools for different workloads rather than a ranking.

Make the concrete point: the same 1.5B model, on CPU for one user, is well served by ONNX
Runtime. On a GPU serving fifty users, vLLM will beat it badly. Neither engine is better; the
workloads are different.

### Summary

- ONNX Runtime beat the PyTorch baseline on your own machine — you now have both numbers
- Thread count peaks near the physical core count, then degrades
- Higher optimization levels trade load time for run speed; which one wins depends on deployment
- ONNX Runtime suits CPU, edge, non-NVIDIA, and prefill-heavy work; GPU serving at concurrency
  belongs to a different engine

**Hook to module 3:** Every measurement so far assumed one request at a time. Real servers get
fifty at once, and the naive approach to that wastes most of an expensive GPU. Module 3 is about
what a purpose-built LLM server does instead.

---

## Notes for Phase 3 (Content Writing)

- **Word budget.** 2.1–2.3 at 1,200–1,600 words; 2.4 at 1,800–2,000. Module total ~6,000 words.
- **Pin the versions.** This module is the course's most version-fragile. State exact tested
  versions of `optimum`, `onnx`, `onnxruntime`, and `transformers` in a callout, and note the date
  tested. Supply a fallback: if export fails, a pre-exported model can be pulled from the Hub so a
  broken toolchain does not block lesson 2.4.
- **Export takes real time.** A 1.5B export can run several minutes on a laptop. Warn students
  before they start it and give them the parity-check reading while it runs.
- **No promised speedup multiples.** Anywhere a number is tempting, phrase it as a range with the
  hardware dependence stated.
- **Define on first use:** ONNX, ONNX Runtime, computation graph, eager execution, operator
  fusion, constant folding, execution provider, partitioning, opset, dynamic axes, tracing,
  intra-op and inter-op threads, I/O binding.
- **Callouts:** *Common mistake* (static shapes; assuming export succeeded means export is
  correct; naming a GPU provider and not checking the partition), *Coming up* (module 3 for
  concurrency, module 4 for the sharper version of the fusion argument, module 6 reuses the
  session config), *Version warning* (the pinned-versions box).

## Notes for Phase 4 (Assessment)

- Given a deployment scenario, choose an execution provider order and defend it
- Given a partition log showing heavy fragmentation, explain the likely slowdown and name a fix
- Given an export that works at 128 tokens and fails at 512, diagnose it (dynamic axes)
- Given a parity check reporting a max difference of 0.4, decide whether to ship it — the answer
  is no, and the reasoning matters more than the verdict
- Given a workload description, choose between ONNX Runtime and a GPU serving engine, with
  reasons

## Open items

- **Apple Silicon coverage.** CoreML operator support for transformer graphs is uneven and moves.
  Phase 3 should test on an M-series machine and, if CoreML underperforms CPU for this model, say
  so plainly in the lesson rather than letting Mac students conclude they misconfigured something.
- **Exercise 2 core count.** Students need their *physical* core count, which is not what most
  tools report by default. Supply the one-liner for each of the three platforms.
