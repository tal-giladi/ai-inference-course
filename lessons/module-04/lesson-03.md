# Lesson 4.3 — Methods and Calibration

**Module 4: Quantization** · 13 minutes · CPU

---

## Introduction

Lesson 4.2 ended with a group of weights ruined by a single outlier. The methods in this lesson
are, more than anything else, different answers to that problem.

You also need to meet calibration — the step that decides what the scale factors actually are, and
the step whose failure mode is the nastiest in this module, because it produces a model that
works, sounds fine, and is quietly worse.

## Two ways to quantize, and why we only need one

**Quantization-aware training (QAT)** trains the model with quantization simulated in the loop, so
the weights learn to be robust to it. Better results, especially at INT4 and below. Requires a
full training pipeline, training data, and substantial compute.

**Post-training quantization (PTQ)** takes a finished model and converts it. Minutes to hours. No
training data, no gradients, no pipeline.

This course uses PTQ exclusively, because PTQ is what essentially everyone deploying an
open-weights model does. You did not train the model; you cannot retrain it; you convert it.

That is the whole comparison. Moving on.

## Calibration

> **Calibration** is running a sample of representative data through the model and recording the
> range of values each layer actually sees, so the quantizer can choose scale factors that fit
> real activations rather than theoretical worst cases.

Without calibration, a quantizer has to assume the worst about what values might flow through. With
it, it knows what values *do* flow through, and can spend its limited precision where the data
actually lives.

Two properties of a good calibration set, and people get them wrong in opposite directions.

**It must be representative.** Calibrate on English news articles and deploy on Python code, and
the quantizer has learned the wrong value ranges. The model will still work. It will be quietly
worse on the thing you actually do.

**It must be sufficient but not large.** A few hundred samples is typically enough. Thousands
mostly cost time. This surprises people who expect a dataset-scale requirement — calibration is
measuring distributions, not learning, and distributions converge quickly.

> **⚠️ The failure mode that should worry you**
>
> A badly calibrated model does not crash. It does not throw a warning. It does not appear in your
> logs.
>
> It produces fluent, confident, slightly worse output. Every response looks reasonable. The
> degradation is only visible if you measure it deliberately against a set of prompts with known
> good answers.
>
> That measurement is lesson 4.4, and it is the only defence there is.

## The three methods

### GPTQ

Quantizes the model **layer by layer**, and — this is the clever part — after quantizing each
group of weights, it adjusts the *remaining* un-quantized weights to compensate for the error just
introduced. Errors do not accumulate; they get partially absorbed by the weights that follow.

Needs calibration data and a GPU to run the quantization itself (the conversion is compute-heavy,
even though the result runs anywhere). Strong INT4 quality.

**Reach for it when:** you are serving on GPU and can afford a one-time conversion that takes real
compute.

### AWQ — activation-aware weight quantization

Start from lesson 4.2's outlier. AWQ's observation is that **not all weights matter equally** — a
small fraction of them, identifiable by looking at the activations that flow through them, have
outsized influence on the output.

So AWQ protects those weights, scaling the rest to accommodate. Rather than letting one important
weight ruin its group's precision, it restructures so the important weights keep their fidelity.

Fast to apply, strong quality, and widely supported by serving engines including vLLM.

**Reach for it when:** you are serving on GPU and want a good default. This is the usual answer.

### GGUF

The format used by the llama.cpp family. Not a single quantization method but a container
supporting a range of quantization levels, with names like `Q4_K_M` — the number is bits per
weight, the suffix indicates the variant and how much of the model is kept at higher precision.

Outstanding CPU support, broad tooling, trivial to run locally.

**Reach for it when:** you are deploying to CPU, running locally, or targeting edge devices. This
is our lab environment, so it is what module 4's lab uses.

## The selection rule

> **CPU, local, or edge → GGUF.**
> **GPU serving → AWQ, or GPTQ if you want to invest more in the conversion.**

That is enough to make a defensible choice for any deployment in this course.

One practical note: **pre-quantized versions of popular models are published on model hubs**, and
downloading one is a completely legitimate production choice. You should still quantize a model
yourself at least once — which is what the lab does — so you understand what you are downloading
and can evaluate whether someone else's calibration suited your use case.

## Doing an AWQ conversion

```python
from awq import AutoAWQForCausalLM
from transformers import AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
OUTPUT = "qwen-awq-int4/"

model = AutoAWQForCausalLM.from_pretrained(MODEL_ID)
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

quant_config = {
    "w_bit": 4,          # 4-bit weights
    "q_group_size": 128, # lesson 4.2's group size
    "zero_point": True,
    "version": "GEMM",
}

# calib_data should REPRESENT YOUR DEPLOYMENT DISTRIBUTION.
# A few hundred samples is enough; matching the domain matters far more
# than the count.
model.quantize(tokenizer, quant_config=quant_config)

model.save_quantized(OUTPUT)
tokenizer.save_pretrained(OUTPUT)
```

> This takes several minutes and prints little. It has not hung.

Check the output: the directory should be roughly a quarter the size of the original, plus
metadata, and the config file records the bit width and group size you chose — worth reading, since
it is what a serving engine reads to know how to load the weights.

## Doing a GGUF conversion

```bash
# Convert to GGUF at full precision first
python llama.cpp/convert_hf_to_gguf.py \
    Qwen/Qwen2.5-1.5B-Instruct \
    --outfile qwen-f16.gguf \
    --outtype f16

# Then quantize to the level you want
./llama.cpp/llama-quantize qwen-f16.gguf qwen-q8.gguf  Q8_0
./llama.cpp/llama-quantize qwen-f16.gguf qwen-q4.gguf  Q4_K_M
```

Reading the level names:

- **`Q8_0`** — 8 bits per weight, simple scheme. Very close to the original in quality
- **`Q4_K_M`** — 4 bits, "K-quant" scheme, Medium variant. Keeps some tensors at higher precision.
  A common default and the one we use

> **⚠️ Version warning**
>
> This ecosystem moves faster than anything else in the course — tool names, script paths, and
> level names all change. The setup guide pins tested versions. If a command above does not exist,
> check the current documentation rather than assuming your installation is broken.

## Practice

### 1. Choose a method

Pick a method and format for each, with one sentence of justification:

1. A CPU laptop application
2. vLLM on an A100
3. A Raspberry Pi
4. A Windows machine with a consumer GPU

<details>
<summary>Answers</summary>

1. **GGUF, `Q4_K_M`.** CPU is exactly what llama.cpp is built for
2. **AWQ INT4.** Widely supported by vLLM, strong quality, fast to apply
3. **GGUF, an aggressive level like `Q4_0`.** Memory is the binding constraint; take the size
   reduction and measure whether quality survives
4. **AWQ or GGUF, and measure both.** Consumer GPU support varies by generation — this is lesson
   4.2's "check, do not assume" case
</details>

### 2. Diagnose a calibration failure

A team quantized their model using general web text as calibration data. It performed fine in
testing. Customers now report degraded quality specifically on medical-terminology queries.

What happened, and what would you change?

<details>
<summary>Answer</summary>

**The calibration data did not represent the deployment distribution.** Medical text produces
different activation patterns than general web text, so the scale factors were fitted to ranges
the production traffic does not actually produce. Precision is being spent in the wrong places.

**The fix:** re-calibrate on a sample of real production queries — a few hundred is enough — and
re-quantize.

The detail worth noticing: **"it passed testing" is entirely consistent with this failure.**
Testing presumably used the same general-purpose prompts as the calibration set, so it exercised
exactly the distribution the model was tuned for. An evaluation set that does not match production
cannot detect a calibration mismatch with production.
</details>

### 3. Predict before you measure

Will INT4 quantization of a **1.5B** model be noticeably worse than FP16 on:

- Simple factual questions?
- Multi-step arithmetic?

<details>
<summary>Answer</summary>

**Factual questions: probably fine.** Recall is fairly robust to quantization noise.

**Multi-step arithmetic: expect real degradation.** Reasoning-style tasks are where quantization
damage shows up first, because a small error early in a chain compounds through every subsequent
step.

And note the model size. **Small models degrade more than large ones under aggressive
quantization** — a 70B model has enough redundancy to absorb the noise; a 1.5B model has much less
slack.

The critical point: **fluency survives long after capability degrades.** A badly quantized model
still writes well-formed sentences. It just gets more of them wrong. Anyone judging quantization
quality by reading a few outputs will conclude everything is fine.

Lesson 4.4 tests this prediction directly, with a prompt set built to detect exactly this.
</details>

## Key takeaways

- This course uses **post-training quantization**; QAT exists and needs a training pipeline
- **Calibration** learns real activation ranges — the sample must match the deployment
  distribution
- A few hundred representative samples is usually enough
- **Bad calibration degrades quality silently.** No error, no warning, just worse answers
- **GPTQ** compensates layer by layer; **AWQ** protects the weights that matter most; **GGUF** is
  the CPU and local champion
- CPU and local → GGUF. GPU serving → AWQ
- Small models are more fragile under aggressive quantization than large ones
- Reasoning degrades before instruction-following, which degrades before fluency

## What's next

Every claim in this module is now testable on your own machine. Quantize the model, measure what
you gained — and then do the part that separates engineering from optimism, and measure what you
lost.
