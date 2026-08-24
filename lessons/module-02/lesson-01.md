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
