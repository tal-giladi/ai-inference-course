# Lesson 2.3 — Export and Verify

**Module 2: ONNX Runtime** · 12 minutes · CPU

---

## Introduction

Time to produce a graph.

Export is usually a single command, and when it works it feels trivial. This lesson spends most of
its time on the two ways it breaks and on the step people skip when it appears to succeed —
because a successful export and a *correct* export are different things, and the difference is
invisible until production.

> **⚠️ Version warning**
>
> This is the most version-sensitive lesson in the course. The versions this lesson was tested
> against are listed in the setup guide. If export fails with an error not described here, check
> your versions before debugging anything else — and use the pre-exported fallback model rather
> than losing the lab to a toolchain problem.

## How export works, and why that matters

Export works by **tracing**. The exporter runs a sample input through the model, records every
operation that executes, and writes the sequence out as a graph.

That mechanism explains both failure modes. The exporter only knows what it saw happen, for the
one input it was given.

### Failure mode 1: shapes get frozen

The tracer saw an input of a specific size — say 128 tokens. Unless you tell it otherwise, the
graph it writes expects exactly that size forever. Send it 512 tokens and it rejects them.

The fix is to declare which dimensions are allowed to vary — the **dynamic axes**. For a language
model, two must be dynamic:

- **batch** — you will want to process more than one sequence at a time
- **sequence length** — prompts vary, and the KV cache grows every step

Getting this wrong produces a model that works perfectly in your test and fails on the second real
request. It is the most common export bug and the reason for exercise 4 below.

### Failure mode 2: unsupported operators

ONNX defines a fixed set of operators, versioned by **opset**. A model using something outside
that set cannot be exported.

Remedies, in escalating order of effort:

1. **Raise the opset version.** Newer opsets cover more operations
2. **Update the exporter.** Support arrives continuously
3. **Replace the operation** in the model with an equivalent that is supported

For mainstream transformer architectures this is now rare — the common building blocks are all
covered. It is worth knowing about because when it does happen, the error message is inscrutable
and you will want to recognize the category immediately.

## Exporting the model

Optimum wraps the export and handles the transformer-specific details:

```bash
optimum-cli export onnx \
    --model Qwen/Qwen2.5-1.5B-Instruct \
    --task text-generation-with-past \
    qwen-onnx/
```

Two flags matter:

- **`--task text-generation-with-past`** — the `with-past` part tells the exporter to include the
  KV cache in the graph's inputs and outputs. Without it you get a graph that recomputes the whole
  sequence every token, which is correct and catastrophically slow. This is module 1's KV cache,
  now as a graph signature
- **The output directory** receives several files, not one

> This export takes several minutes on a laptop and produces no output while it works. It has not
> hung. Start it now, and read the rest of this lesson while it runs.

### What you get

```
qwen-onnx/
├── model.onnx              the graph structure — small
├── model.onnx_data         the weights — ~3 GB
├── config.json             model configuration
├── tokenizer.json          tokenizer
└── ...
```

The weights live in a separate file because the graph format has a 2 GB size limit that model
weights blow straight through. The graph references the external data file; both must travel
together. This matters in module 6, when you decide where weights live in a container.

## Verifying the export

**A successful export is not a correct export.** The export can complete, produce valid files,
load without error, and generate fluent text — while computing something subtly different from the
original model.

So verify. Run the same input through both models and compare the numbers.

```python
"""Verify that the exported ONNX graph matches the original model."""

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from optimum.onnxruntime import ORTModelForCausalLM

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
ONNX_DIR = "qwen-onnx/"
TOLERANCE = 1e-3

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
torch_model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float32)
onnx_model = ORTModelForCausalLM.from_pretrained(ONNX_DIR)


def compare(text: str) -> None:
    inputs = tokenizer(text, return_tensors="pt")

    with torch.no_grad():
        torch_logits = torch_model(**inputs).logits.numpy()
    onnx_logits = onnx_model(**inputs).logits.numpy()

    max_diff = np.max(np.abs(torch_logits - onnx_logits))
    passed = max_diff < TOLERANCE

    print(f"  tokens: {inputs['input_ids'].shape[1]}")
    print(f"  max absolute difference: {max_diff:.2e}")
    print(f"  {'PASS' if passed else 'FAIL'} (tolerance {TOLERANCE:.0e})")


print("Short input:")
compare("The capital of France is")

print("\nLong input (a length never seen during export):")
compare("The quick brown fox jumps over the lazy dog. " * 60)
```

### Reading the result

> **📐 The tolerance rule**
>
> - **Differences up to about `1e-3`** — ordinary floating-point divergence. Fusion reorders
>   arithmetic, and floating point is not associative. Expected and fine
> - **Differences much larger than that** — something is actually wrong. Most often a shape that
>   should be dynamic and is not, or an unintended precision change during export

A passing run looks like:

```
Short input:
  tokens: 6
  max absolute difference: 3.81e-05
  PASS (tolerance 1e-03)
```

A failure looks like a difference of `0.4`, or an outright shape error on the long input. Either
way, do not proceed — a graph that computes something else is worse than no graph.

## Practice

Work through these in order. This is the fragile step, so go carefully.

### 1. Export

Run the export command above. Note the wall-clock time it takes.

### 2. Inventory the output

List the files in `qwen-onnx/` and identify each one. What is the total size on disk? How does it
compare to the original model's 3.08 GB from module 1?

<details>
<summary>What to expect</summary>

Roughly the same total size, because the weights are the same weights in the same precision. ONNX
does not compress. If your export is dramatically smaller, check whether it exported in a
different precision than you intended.
</details>

### 3. Verify at 128 tokens

Run the parity check on the short input. Record the max absolute difference.

### 4. Verify at 512 tokens

Run it on the long input — **a length the exporter never saw**.

> This is the exercise that proves your dynamic axes are right. If step 1 was done wrong, this is
> where it surfaces, and that is exactly what it is for. A model that passes at the export length
> and fails at any other length has frozen shapes.

Record the result. If it fails, re-export with dynamic axes declared and try again.

## Key takeaways

- Export works by **tracing**, which is why it captures shapes and can miss operations
- Declare **batch and sequence dimensions dynamic**, or the graph accepts only one input size
- Use `--task text-generation-with-past` so the KV cache is part of the graph
- Weights live in a separate file because of a 2 GB format limit; they must travel together
- **Always verify parity**, at a stated tolerance, at a length you did not export with
- Differences up to ~`1e-3` are floating-point noise; much larger means a real bug

## What's next

The graph is exported and proven correct. It is also not yet tuned.

ONNX Runtime has a handful of session settings that change throughput substantially, and the right
values depend on the machine in front of you rather than on anything you can look up. In the lab
you will find yours, measure the improvement against your module 1 baseline, and decide when this
engine is the right tool at all.
