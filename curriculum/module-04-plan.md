# Module 4 — Quantization

**Module plan — Phase 2 (Module Architecture)**

**Duration:** 50 minutes | **Hardware:** CPU only, no spend | **Prerequisites:** Modules 1–3

---

## Module Purpose

Modules 2 and 3 made better use of the bytes being moved. This module removes bytes. It is the
single largest lever in the course — a 4x reduction in model size is routine — and it is the only
lever that can damage the model's output.

So the module has two jobs, and the second matters more. The first is mechanical: shrink the
model. The second is professional: **prove what the shrinking cost.** Quantization is where
engineers most often ship something worse without knowing, because the model still produces
fluent text and fluent text reads as working. The module's assessment weight sits on the
measurement, not the conversion.

## Module Learning Objectives

- **LO1** — Distinguish the common numeric formats (FP16, BF16, FP8, INT8, INT4) by memory
  footprint and by where hardware support actually exists.
- **LO2** — Apply post-training quantization using GPTQ, AWQ, or GGUF, and explain what
  calibration data does and why a bad calibration set produces a bad model.
- **LO3** — Measure the quality cost of quantization with a repeatable evaluation, and decide
  whether the trade is acceptable for a stated use case.

## Lesson Sequence

| # | Lesson | Time | Serves | Depends on |
|---|--------|------|--------|-----------|
| 4.1 | Why Smaller Weights Run Faster | 12 min | LO1 (motivation) | Module 1, lesson 1.2 |
| 4.2 | The Format Landscape | 12 min | LO1 | 4.1 |
| 4.3 | Methods and Calibration | 13 min | LO2 | 4.2 |
| 4.4 | Lab — Shrink It and Prove It | 13 min | LO3 | all |
| | **Total** | **50 min** | | |

Lesson 4.1 is short and leans entirely on module 1's bandwidth ceiling. If a student did not
absorb "decode is memory-bandwidth-bound," this module reads as magic; Phase 3 should re-derive
the ceiling in two sentences rather than assume it.

---

## Lesson 4.1 — Why Smaller Weights Run Faster

**Time:** 12 minutes | **Objective:** motivates LO1

### Concept

Restate module 1's ceiling, because everything here follows from it:

```
decode ceiling in tokens/sec  ≈  memory bandwidth  ÷  weight bytes
```

Weight bytes is in the denominator. Halve it and the ceiling doubles. That is the entire
mechanism, and it is worth stating that plainly before any format detail:

> **Quantization speeds up decode primarily because there is less to read, not because the
> arithmetic is faster.**

This surprises people, so make it explicit. Students assume integer math is quicker than floating
point. On modern hardware that is a secondary effect at best, and on some hardware INT4 weights
are actually converted back to a floating-point format before multiplication. The win is still
real, because the expensive part was the trip from memory, not the multiply.

**The consequence to draw out:** quantization helps decode a lot and helps prefill much less.
Prefill is compute-bound — it does plenty of arithmetic per byte loaded, so loading fewer bytes
does not unblock it. A student running a classification workload (all prefill) who quantizes and
sees little speedup has not made a mistake; they have optimized the wrong bottleneck. Say this in
the lesson, because it is the kind of result that makes people distrust a correct technique.

**Secondary wins worth naming:** the model fits on cheaper hardware; more VRAM is left for KV
cache, which module 3 established means more concurrent requests; and models load faster, which
module 7 turns into money via cold starts.

### Example

Price all three variants of Qwen2.5-1.5B against a 50 GB/s laptop, extending the module 1 table
the student already has:

```
FP16   1.54B x 2 bytes    = 3.08 GB   ceiling ≈ 16 tok/s
INT8   1.54B x 1 byte     = 1.54 GB   ceiling ≈ 32 tok/s
INT4   1.54B x 0.5 bytes  = 0.77 GB   ceiling ≈ 65 tok/s
```

Immediately add the honesty caveat, in the lesson text, not a footnote: **real INT4 models do not
hit 4x.** Quantized formats store scale and zero-point metadata per group of weights, some layers
are commonly left at higher precision, and dequantization costs something. A realistic
expectation is 2.5–3.5x from INT4, not 4x. Students who were promised 4x and measure 3x will
think they failed; students told 2.5–3.5x and measuring 3x have confirmed the theory.

Then the fit consequence, connecting to module 3: on a 16 GB GPU, FP16 weights leave ~13 GB for
cache; INT4 leaves ~15 GB. At 28 KB per token that is roughly 460,000 versus 540,000 tokens of
cache — meaningful concurrency, bought for free alongside the speedup.

### Practice

1. **Recompute your own ceiling.** Using the bandwidth figure from module 1, calculate your
   predicted INT8 and INT4 ceilings. Write both down; lesson 4.4 measures against them.
2. **The prefill question.** *You run a document classification service: 2,000-token inputs,
   one-token outputs. You quantize to INT4. Estimate the speedup.* Model answer: small. The
   workload is essentially all prefill, which is compute-bound. You will gain from the smaller
   memory footprint and better batching, but not from the bandwidth effect. This is the
   most valuable question in the lesson.
3. **The concurrency question.** Quantizing frees 2 GB of VRAM. At 28 KB per token and 400-token
   average conversations, how many more concurrent requests? *(≈ 71,000 more tokens of cache ≈
   178 more conversations.)*

### Summary

- Decode is memory-bandwidth-bound; smaller weights mean a higher ceiling
- The speedup comes from moving fewer bytes, not from faster arithmetic
- Prefill-heavy workloads benefit much less — check which phase dominates before expecting a win
- Expect 2.5–3.5x from INT4, not the theoretical 4x
- Freed memory becomes KV cache, which becomes concurrency

**Hook to 4.2:** "Smaller" is not one thing. There are several ways to use fewer bits, they differ
in more than size, and picking one requires knowing what your hardware actually supports.

---

## Lesson 4.2 — The Format Landscape

**Time:** 12 minutes | **Objective:** LO1

### Concept

Explain what a number format has to spend bits on, in plain language and without IEEE detail:
**range** (how large and small a value can be) and **precision** (how finely values are
distinguished). Every format is a choice about how to split a fixed budget between them.

The formats students will meet:

| Format | Bytes | The one-line story |
|--------|-------|--------------------|
| **FP32** | 4 | Full precision. Training's default. Rarely used for inference now |
| **FP16** | 2 | Half precision. The inference default. Narrow range — can overflow |
| **BF16** | 2 | Same size, same *range* as FP32, less precision. Overflows less; needs newer hardware |
| **FP8** | 1 | Recent. Excellent on hardware that supports it natively, useless on hardware that does not |
| **INT8** | 1 | Integers plus a scale factor. Broad, mature hardware support |
| **INT4** | 0.5 | Aggressive. Biggest win, largest quality risk, needs careful method choice |

**The idea that makes integer formats work**, and the one students must actually retain:

> An integer format stores small whole numbers plus a **scale factor** — a floating-point
> multiplier that maps them back to real values. Because weights within a small group have similar
> magnitudes, one scale can serve a whole group accurately.

This is why **group size** appears in every quantization config. Smaller groups mean more scale
factors — better accuracy, slightly larger files. Group size 128 is the common default. Mention
that the metadata overhead is exactly why INT4 files are not precisely one quarter of FP16.

**The hardware-support warning, given its own callout.** A format your hardware does not support
natively must be emulated: unpacked and converted before use. Sometimes that is still a net win,
because the bandwidth saving exceeds the conversion cost. Sometimes it is slower than not
quantizing. The rule to give students is procedural, not memorized: **check what your target
hardware supports before choosing a format, and measure rather than assume.** Specific hardware
generations change too fast to memorize and will date the course.

**Not all weights get quantized.** Real pipelines commonly keep embeddings, normalization
parameters, and sometimes the output layer at higher precision, because they are small and
disproportionately sensitive. This is another reason for the gap between theoretical and actual
size.

### Example

Show one concrete group being quantized to INT4 with real numbers: eight weights, find the group
maximum, compute the scale, map each weight to a 4-bit integer, then map back and show the
reconstruction error per weight. Small enough to follow by hand, and it makes "quantization error"
a thing students have seen rather than a phrase.

Then show the same eight weights with one large outlier among them, and let the reconstruction
error on the other seven visibly worsen. Do not explain the fix — that is lesson 4.3, and the
setup makes AWQ's motivation land.

### Practice

1. **Size arithmetic.** A 7B model in FP16, INT8, INT4, and INT4 with 128-group metadata overhead.
   Which fit on a 16 GB GPU with 3 GB reserved for cache and activations? *(14 / 7 / 3.5 / ~3.9 GB
   — FP16 does not fit; the rest do, with very different cache headroom.)*
2. **Format selection.** Three deployment targets — a CPU-only server, a current NVIDIA data
   centre GPU, an older consumer GPU — pick a format for each and say what you would verify first.
   *(The verification step is the graded part.)*
3. **Group size judgment.** *Would group size 8 be better than 128?* Answer: more accurate, more
   metadata, larger file, more dequantization work. Whether it is better depends on whether the
   accuracy was insufficient — which you can only know by measuring, which is lesson 4.4.

### Summary

- Formats trade range against precision within a fixed bit budget
- Integer formats store small integers plus a per-group scale factor
- Group size trades accuracy against metadata overhead; 128 is a common default
- Unsupported formats are emulated, which may or may not still be a win — verify on your hardware
- Sensitive layers are often left at higher precision, so real files exceed theoretical sizes

**Hook to 4.3:** Knowing you want INT4 does not tell you *which* weights get which scale, or how
to protect the ones that matter. That is what the quantization methods differ on.

---

## Lesson 4.3 — Methods and Calibration

**Time:** 13 minutes | **Objective:** LO2

### Concept

**Post-training quantization versus quantization-aware training.** PTQ takes a finished model and
converts it — minutes to hours, no training data, no gradient work. QAT trains the model with
quantization simulated in the loop, producing better results at INT4 and below, and requiring a
full training pipeline. State that this course uses PTQ exclusively, that PTQ is what almost
everyone deploying an open-weights model does, and move on. One paragraph, no more.

**Calibration**, defined before the methods that use it:

> **Calibration** is running a sample of representative data through the model and recording the
> range of values each layer actually sees, so the quantizer can choose scale factors that fit
> real activations rather than theoretical worst cases.

Two properties of a good calibration set, both of which students get wrong in opposite
directions:

- **Representative.** Calibrating on English news and deploying on Python code gives the quantizer
  the wrong value ranges. The model will work and will be quietly worse.
- **Sufficient but small.** A few hundred samples is typically enough. Thousands mostly cost time.
  This surprises people who expect a dataset-sized requirement.

Make the failure mode vivid, because it is invisible: a badly calibrated model does not crash. It
produces fluent, confident, slightly worse output. Nothing in the logs indicates a problem. The
only defence is the evaluation in lesson 4.4.

**The three methods**, each in a short paragraph with a clear "reach for this when":

- **GPTQ** — quantizes layer by layer, adjusting remaining weights to compensate for the error
  introduced so far. Needs calibration data and a GPU to run the quantization itself. Strong INT4
  results. Reach for it when serving on GPU and you can afford the one-time conversion.
- **AWQ** — activation-aware. Observes that a small fraction of weights matter disproportionately
  (this is the outlier from 4.2's example) and protects them, scaling the rest. Fast to apply,
  strong quality, widely supported by serving engines including vLLM. Reach for it as the default
  for GPU serving.
- **GGUF** — the llama.cpp family's format, with a range of quantization levels in one container.
  Outstanding CPU support, broad tooling, easy to run locally. Reach for it for CPU deployment,
  local use, and edge — which is exactly this module's lab environment.

Give students the selection rule rather than a ranking: **CPU or local → GGUF. GPU serving →
AWQ, or GPTQ if you want the extra conversion effort.** Note that pre-quantized versions of
popular models are published on the Hub, and that downloading one is a legitimate production
choice — but that they should quantize once themselves to understand what they are downloading.

### Example

Walk one AWQ conversion end to end: loading the model, supplying the calibration set, the config
(bit width, group size), running it, and inspecting the output — file size before and after, and
what the config file records. Note the wall-clock time so nobody thinks it hung.

Then show a GGUF conversion at two levels, since the lab uses CPU, and explain how to read the
level names, which are otherwise cryptic — the number is bits per weight and the suffix indicates
the variant.

**Content Writer:** verify current tool names, APIs, and GGUF level naming at authoring time, and
pin versions. This ecosystem moves faster than anything else in the course.

### Practice

1. **Choose a method.** Four scenarios — CPU laptop app; vLLM on an A100; a Raspberry Pi; a
   Windows machine with a consumer GPU. Pick a method and format for each, one sentence of
   justification.
2. **Diagnose a calibration failure.** *A team quantized their model on general web text. It works
   fine in testing but customers report degraded quality on their medical-terminology queries.
   What happened, and what would you change?* Model answer: calibration data did not represent the
   deployment distribution, so scale factors are wrong for the activations that domain produces.
   Re-calibrate on samples of real production queries. Note that "it passed testing" is
   consistent with the failure, because testing used the same wrong distribution.
3. **Predict.** Before running it: will INT4 GGUF of a 1.5B model be noticeably worse than FP16 on
   simple factual questions? On multi-step arithmetic? *Model answer: small models degrade more
   than large ones under aggressive quantization, and reasoning-style tasks degrade before
   fluency does. Fluent output is not evidence of preserved capability.* Lesson 4.4 tests this
   prediction directly.

### Summary

- This course uses post-training quantization; QAT exists and needs a training pipeline
- Calibration learns real activation ranges; the sample must match the deployment distribution
- A few hundred representative samples is usually enough
- Bad calibration degrades quality silently — no error, just worse answers
- CPU and local → GGUF; GPU serving → AWQ, or GPTQ for extra effort
- Small models are more fragile under aggressive quantization than large ones

**Hook to 4.4:** Every claim in this module is now testable on your own machine. Quantize the
model, measure what you gained, and — the part that separates engineering from optimism —
measure what you lost.

---

## Lesson 4.4 — Lab: Shrink It and Prove It

**Time:** 13 minutes | **Objectives:** LO3

### Concept

Two paragraphs on how to evaluate, then to the terminal.

**Perplexity is a smoke test, not an answer.** Define it in one sentence — roughly, how surprised
the model is by text it should find unsurprising, lower being better — and state its limitation
plainly: it measures language modelling on a text sample, not whether the model can still do the
job you need. A model can hold perplexity nearly constant and lose arithmetic ability. Use
perplexity to catch catastrophic damage quickly; use task evaluation to make the decision.

**Task evaluation is the real answer.** Fix a prompt set, run it through every variant, score the
outputs with a consistent rule, and compare. The prompt set must exercise what the deployment
actually needs, which for this lab means a deliberate mix of easy and hard.

### Example

Supply the 30-prompt evaluation set as a fixture file, structured so degradation is visible rather
than hoped for:

- **10 factual recall** — short, checkable answers. Usually survive quantization well
- **10 instruction-following** — format compliance ("answer in exactly three words", "reply with
  valid JSON"). Degrade before fluency does
- **10 multi-step reasoning** — small arithmetic and logic word problems. Degrade first and worst

Each prompt ships with an expected answer and a scoring rule simple enough to apply consistently:
exact match where possible, a stated rubric where not. Provide the scoring script.

The three-way split is deliberate and should be explained to students: if the evaluation only
contained factual recall, INT4 would look free. The reasoning subset is where the cost shows up,
and building an eval that can detect a problem is the professional skill on display.

### Practice

**1 — Quantize.** Produce INT8 and INT4 GGUF variants of Qwen2.5-1.5B. Record conversion wall
time and resulting file size for each.

**2 — Measure the gain.** Run the module 1 benchmark script — unchanged, same warmup discipline —
against FP16, INT8, and INT4. Record TTFT, TPOT, tokens/sec, load time, and file size. Add three
rows to `results.md`.

Then compare measured tokens/sec against each variant's calculated ceiling from lesson 4.1's
practice. Same success criterion as module 1: below the ceiling and within striking distance is
healthy; above it means the arithmetic is wrong.

**3 — Measure the cost.** Run all 30 evaluation prompts through all three variants. Score them.
Produce a table of accuracy by category:

| Variant | Factual /10 | Instruction /10 | Reasoning /10 | Total /30 |
|---------|-------------|-----------------|---------------|-----------|

*Expected finding: factual scores hold, instruction-following slips slightly, reasoning drops
most — with INT4 worse than INT8.* Tell students in advance that this shape is expected and that
their job is to measure the magnitude on their own model, not to reproduce a specific number. If
a student's reasoning scores do not drop, that is a legitimate result worth reporting, not a
failed lab.

**4 — Make the call and defend it.** Write two sentences recommending one variant for a
customer-facing chatbot, citing your own numbers for both speed and quality.

Then a second, deliberately different scenario: an offline pipeline summarizing ten thousand
documents overnight, where latency is irrelevant and cost is not. Which variant now, and why?
Students should reach a different answer, and the point of the pairing is that the "best" variant
is a property of the use case, not of the model. This exact reasoning is the capstone's decision
memo in miniature.

### Summary

- You measured both what quantization gained and what it cost — most people only measure the gain
- Perplexity catches catastrophes; task evaluation informs decisions
- Quality loss is uneven: reasoning degrades before instruction-following, which degrades before
  fluency
- Fluent output is not evidence of preserved capability
- The right variant depends on the use case; two reasonable engineers can choose differently and
  both be right, if both measured

**Hook to module 5:** You now have five variants and a pile of numbers gathered slightly
differently each time. Module 5 turns that into a benchmark you would be willing to defend, and
teaches you to read it to find what is actually limiting you.

---

## Notes for Phase 3 (Content Writing)

- **Word budget.** 4.1–4.3 at 1,300–1,700 words; 4.4 at 1,800–2,000. Module total ~6,500 words.
- **Never promise 4x.** Every speedup claim is a range with the reason for the gap stated.
- **The evaluation fixture is the module's most important asset.** 30 prompts, three categories,
  expected answers, scoring rules, and a scoring script. Reused in the capstone.
- **Hardware support claims must be procedural, not specific.** Teach "check and measure," not
  "generation X supports format Y" — the latter dates fast.
- **Verify tool APIs and GGUF level naming** at authoring time; pin every version.
- **Conversion time warning.** INT4 conversion of a 1.5B model on a laptop can take a while. State
  expected duration so nobody kills a working process.
- **Define on first use:** quantization, scale factor, zero point, group size, range, precision,
  post-training quantization, quantization-aware training, calibration, outlier weights,
  dequantization, perplexity, GPTQ, AWQ, GGUF.
- **Callouts:** *Formula* (ceiling recomputed per format), *Common mistake* (expecting 4x;
  quantizing a prefill-bound workload and concluding it does not work; shipping without an eval;
  reading fluency as correctness), *Hardware warning* (unsupported formats get emulated),
  *Coming up* (module 5 formalizes the comparison, module 7 turns the size reduction into money).

## Notes for Phase 4 (Assessment)

- Given bandwidth and a format, compute the decode ceiling
- Given a prefill-dominated workload, predict quantization's effect — the answer is "little," and
  the reasoning is the point
- Given a model and a GPU, determine which formats fit and how much cache headroom each leaves
- Given a scenario with domain-specific traffic, identify a calibration mismatch from symptoms
- Given an eval table where reasoning dropped 30% and fluency held, decide whether to ship for a
  stated use case — with different correct answers for a chatbot and a batch pipeline
- Given only a perplexity delta, explain why it is insufficient evidence to ship

## Open items

- **INT4 on a 1.5B model may degrade more than expected**, since small models are the fragile
  case. Phase 3 must run the full evaluation on all three variants before writing 4.4 and report
  the actual observed shape. If INT4 degrades severely, that is a *better* lesson than a mild
  result — but it must be written from measured data, and the lab's framing changes accordingly.
- **Conversion tooling on Windows** is the roughest path in this module. Phase 3 should test it
  and, if needed, provide pre-quantized artifacts on the Hub as a documented fallback so the
  evaluation exercises remain completable.
