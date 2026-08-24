# Module 4 Quiz — Quantization

**8 questions · ~25 minutes · Open notes**

---

## Question 1 — Calculation

A machine has **80 GB/s** of memory bandwidth. A model has **3 billion parameters**.

Compute the decode ceiling in tokens/sec for FP16, INT8, and INT4.

---

## Question 2 — Prediction with reasoning

A team runs a **reranking service**: 1,500-token documents in, a single relevance score out. They
quantize from FP16 to INT4 and measure almost no speedup.

**a)** Explain why.
**b)** Did they do something wrong?
**c)** What would actually help this service?

---

## Question 3 — Calculation

A 7B model on a **24 GB GPU**. KV cache is 128 KB per token. You want 4,096-token contexts.

Compute, for FP16 / INT8 / INT4:

**a)** Weight memory
**b)** Remaining VRAM for cache, assuming 2 GB reserved for activations
**c)** How many concurrent 4,096-token conversations each supports

---

## Question 4 — Multiple choice

A colleague reports that quantizing to INT4 made their model **4.1× faster** than the FP16
baseline.

What should you suspect?

- **A.** They used an unusually effective quantization method
- **B.** Their FP16 baseline was measured without a warmup run
- **C.** Their model has grouped-query attention
- **D.** Nothing — 4× is the expected result for INT4

---

## Question 5 — Diagnosis

A company deployed a quantized model for their customer support assistant. It scored well in
testing. Three weeks after launch, support agents report the assistant has become noticeably worse
at handling queries about their product's technical specifications, though it still writes
fluently.

The team quantized using a general-purpose text corpus for calibration.

**a)** What is the most likely cause?
**b)** Why did testing not catch it?
**c)** What would you change?

---

## Question 6 — Interpretation

An evaluation across three variants:

| Variant | Factual /10 | Instruction /10 | Reasoning /10 | Speed vs FP16 |
|---|---|---|---|---|
| FP16 | 9 | 9 | 8 | 1.0× |
| INT8 | 9 | 9 | 7 | 1.8× |
| INT4 | 9 | 7 | 4 | 3.1× |

Decide which variant to deploy for each, with one sentence of justification:

**a)** A customer-facing assistant that answers questions about pricing and quantities
**b)** An offline pipeline generating first-draft summaries, reviewed by humans before publication
**c)** An autocomplete feature suggesting the next few words as a user types

---

## Question 7 — Short answer

Your colleague says: *"I quantized the model and read through twenty outputs. They all look great.
Ship it."*

Explain why this is insufficient evidence, in two sentences.

---

## Question 8 — Multiple choice

Which is the strongest reason **not** to rely on perplexity alone when deciding whether to ship a
quantized model?

- **A.** Perplexity is expensive to compute
- **B.** Perplexity measures language modelling on a text sample, not whether the model can perform
  your task
- **C.** Perplexity is only defined for FP16 models
- **D.** Perplexity does not account for inference speed

---
---

# Answer Key

## Question 1

```
FP16:  3e9 × 2   = 6.0 GB    →  80e9 ÷ 6.0e9  ≈ 13.3 tokens/sec
INT8:  3e9 × 1   = 3.0 GB    →  80e9 ÷ 3.0e9  ≈ 26.7 tokens/sec
INT4:  3e9 × 0.5 = 1.5 GB    →  80e9 ÷ 1.5e9  ≈ 53.3 tokens/sec
```

Credit for noting these are **ceilings** — real measurements land below them, and INT4 in practice
delivers 2.5–3.5× rather than the theoretical 4×.

*Tests: LO1 — the formula, applied to unfamiliar numbers.*

## Question 2

**a)** The workload is **prefill-dominated** — 1,500 tokens in, effectively one out. Prefill is
compute-bound, not memory-bandwidth-bound. Quantization's speedup mechanism is reading fewer bytes,
which addresses a bottleneck this workload does not have.

**b) No.** The technique works exactly as documented. They applied it to a workload whose dominant
phase it does not accelerate. The mistake was not diagnosing the bottleneck first.

**c)** Faster compute — a GPU, or a better-optimized engine. **ONNX Runtime is a strong candidate
here** (module 2, lesson 2.4): prefill-heavy classification and reranking on CPU is its best case.
Batching would also help, since throughput rather than single-request latency is likely what
matters for a reranking service.

Quantization is still worth keeping for the memory saving and better batching — just not for the
speedup they expected.

*Tests: LO1 and module 5's diagnostic discipline — the most valuable question in the module.*

## Question 3

**a) Weights**
```
FP16:  14.0 GB      INT8:  7.0 GB      INT4:  3.5 GB
```

**b) Remaining for cache** (24 GB − weights − 2 GB activations)
```
FP16:  24 − 14 − 2 =  8.0 GB
INT8:  24 −  7 − 2 = 15.0 GB
INT4:  24 − 3.5 − 2 = 18.5 GB
```

**c) Concurrent 4,096-token conversations** (each needs `4,096 × 128 KB ≈ 524 MB`)
```
FP16:   8.0e9 ÷ 524e6 ≈ 15 conversations
INT8:  15.0e9 ÷ 524e6 ≈ 28 conversations
INT4:  18.5e9 ÷ 524e6 ≈ 35 conversations
```

**The point:** INT4 is 4× smaller than FP16 in weights but supports only **2.3×** the concurrency,
because activations and cache do not shrink. Full marks for observing that the concurrency gain is
sublinear in the weight reduction.

*Tests: LO1 — quantization's memory benefit, quantified realistically.*

## Question 4 — **B. The FP16 baseline was measured without a warmup**

4.1× **exceeds the theoretical maximum**. INT4 is 4× smaller, so 4× is the absolute ceiling — and
real implementations land at 2.5–3.5× because of metadata, higher-precision layers, and
dequantization cost.

Measuring above the ceiling means the baseline was inflated. A missing warmup on the FP16 run is the
most common cause: the baseline absorbed model-loading and cache-warming costs that the INT4 run
did not.

- **A** cannot break a physical bound
- **C** affects KV cache size, not weight bytes
- **D** is the misconception the question targets

*Tests: LO1 and LO3 — recognizing an impossible result. Deliberately unachievable.*

## Question 5

**a) A calibration mismatch.** The calibration corpus was general-purpose text, but production
traffic is technical product queries. Those produce different activation distributions, so the scale
factors were fitted to ranges the real traffic does not produce. Precision is being spent in the
wrong places.

**b) Testing used the same distribution as calibration.** If the test prompts were also
general-purpose, they exercised exactly the distribution the model was tuned for. **An evaluation
set that does not match production cannot detect a mismatch with production.**

Note also that the symptom is subtle: it still writes fluently. Fluency survives long after
capability degrades, so nothing looked broken.

**c)** Two changes:

1. **Re-calibrate on a few hundred real production queries** and re-quantize
2. **Rebuild the evaluation set from real traffic**, so the next quantization decision is made with
   evidence that can actually detect a problem

*Tests: LO2 — the failure mode with no error message.*

## Question 6

**a) FP16, or INT8 at a push.** Pricing and quantities are arithmetic. INT4's reasoning score of
4/10 is disqualifying — the assistant would give customers wrong numbers. INT8 loses one reasoning
point for a 1.8× speedup, which is defensible if latency matters; INT4 is not.

**b) INT4.** No latency pressure, high volume so the 3.1× compounds, and human review catches
errors. The reasoning drop is acceptable because the failure mode is caught downstream.

**c) INT4.** Autocomplete needs speed above all — a slow suggestion is a useless suggestion. The
task is essentially next-token fluency, where INT4 holds up (factual 9/10 unchanged); it does not
require multi-step reasoning at all.

**Three scenarios, three different answers, from one table.** Full marks require the justification
tying the choice to the specific requirement.

*Tests: LO3 — the core judgment this module builds.*

## Question 7

Model answer:

> *Reading outputs tests fluency, and fluency is the last thing quantization damages — reasoning and
> instruction-following degrade well before the text stops reading naturally. Twenty unscored
> outputs with no expected answers cannot detect a model that is confidently getting more things
> wrong, which is exactly what a quantization regression looks like.*

Full marks require both: the fluency point, and the absence of ground truth to score against.

*Tests: LO3 — the module's central discipline.*

## Question 8 — **B. Perplexity measures language modelling, not your task**

A model can hold perplexity nearly constant while losing the ability to follow a format or complete
a chain of arithmetic. Perplexity is a useful smoke test for catching catastrophic damage quickly;
it cannot support a shipping decision.

- **A** is false — it is cheap
- **C** is false
- **D** is true but irrelevant; nobody expects a quality metric to measure speed

*Tests: LO3 — knowing the limits of the cheap metric.*
