# Module 1 — Inference Fundamentals and Metrics

**Module plan — Phase 2 (Module Architecture)**

**Duration:** 45 minutes | **Hardware:** CPU only, no spend | **Prerequisites:** none (first module)

---

## Module Purpose

Every later module in this course is an attempt to make a number go up or down. This module
produces those numbers and the vocabulary for talking about them. Students watch a real model
generate text slowly on their own laptop, learn to say precisely *where* the time went, and
learn to predict from arithmetic alone whether a model will fit on hardware they haven't rented
yet.

The module's real job is to install a habit: **measure before you optimize, and report
percentiles rather than a number you liked.** If students leave module 1 without that habit,
modules 2 through 8 become a tour of tools rather than a course in engineering.

## Module Learning Objectives

Carried from `course-outline.md`. After this module a student can:

- **LO1** — Explain the difference between the prefill and decode phases of generation, and
  identify which one dominates for a given request shape.
- **LO2** — Calculate the memory a model needs — weights plus KV cache — for a given batch size
  and sequence length, and predict whether it fits in a given amount of RAM or VRAM.
- **LO3** — Measure and report time-to-first-token, time-per-output-token, and tokens-per-second
  for a running model.

## Lesson Sequence

| # | Lesson | Time | Serves | Depends on |
|---|--------|------|--------|-----------|
| 1.1 | Two Phases, Not One | 10 min | LO1 | — |
| 1.2 | The Memory Bill | 12 min | LO2 | 1.1 (needs the KV cache concept) |
| 1.3 | The Four Numbers | 10 min | LO3, LO1 | 1.1 (TTFT/TPOT map onto prefill/decode) |
| 1.4 | Lab — Where Does the Time Go? | 13 min | LO1, LO2, LO3 | 1.1, 1.2, 1.3 |
| | **Total** | **45 min** | | |

The dependency chain is strictly linear — each lesson consumes the previous one's vocabulary.
Lesson 1.4 is the integrating practice: it is where all three objectives are exercised together
against a running model, and it produces the results file that every subsequent module appends
to.

**Pre-module setup** (student does this before the session, not during it): install Python 3.10+,
create a virtual environment, `pip install` the transformers stack, and download
Qwen2.5-1.5B-Instruct (~3 GB). Ship this as a separate one-page setup guide with a verification
snippet that prints the model config — lesson 1.2 reads numbers straight out of that config, so
a student who skipped setup is blocked at the 10-minute mark.

---

## Lesson 1.1 — Two Phases, Not One

**Time:** 10 minutes | **Objective:** LO1

### Concept

Students arrive believing generation is one uniform process: text goes in, text comes out, and
it takes however long it takes. Break that.

Generation has two phases with completely different performance characteristics:

- **Prefill** — the model reads the entire prompt at once. Every token in the prompt is processed
  in parallel, in a single forward pass. This is heavy arithmetic on a lot of data at once, and
  hardware is good at it. Cost scales with **prompt length**.
- **Decode** — the model produces output one token at a time, and each token must wait for the
  one before it, because the model needs to see what it just said to decide what to say next.
  Every step is a full pass through the model to produce a *single* token. Cost scales with
  **output length**.

The line that should stick: *prefill is a sprint through a lot of work; decode is a long walk
where you do a small amount of work over and over and cannot skip ahead.*

**Why the asymmetry exists** — keep this to one paragraph, no attention math. Prefill can process
1,000 prompt tokens simultaneously because they are all already known. Decode cannot process
token 5 before token 4 exists. Parallelism is available in one phase and structurally
unavailable in the other. That single fact drives most of this course.

**Misconception to kill explicitly:** "long prompts are slow." Long prompts are slow *to start*
and often barely affect the rest. A 2,000-token prompt with a 20-token answer and a 20-token
prompt with a 2,000-token answer have wildly different profiles even though both move ~2,000
tokens.

### Example

A worked comparison of two request shapes on the same model, same hardware:

| Shape | Prompt | Output | Where the time goes |
|-------|--------|--------|---------------------|
| Summarization | 2,000 tokens | 100 tokens | Prefill-dominated |
| Chat reply | 30 tokens | 500 tokens | Decode-dominated |

Walk through both in prose and state which one a user *perceives* as slow and why — the
summarization request feels slow to start but then finishes fast; the chat reply starts almost
instantly and then trickles. Same total tokens, opposite user experience, and they need opposite
fixes.

### Practice

Quick paper exercise, no code. Give students four request shapes and ask them to label each
prefill-dominated or decode-dominated, and predict which would benefit from a faster processor
versus faster memory:

1. RAG question-answering: 4,000-token retrieved context, 150-token answer
2. Code autocomplete: 500-token file context, 15-token completion
3. Story generation: 40-token prompt, 1,500-token output
4. Classification: 200-token document, 1-token label ("spam"/"not spam")

Answers with reasoning in the lesson. Item 4 is the interesting one — it is essentially *all*
prefill, which is why classification workloads behave nothing like chat workloads and are often
better served by a completely different engine. Flag that this is foreshadowing for module 2.

### Summary

- Generation is two phases: prefill (parallel, reads the prompt) and decode (sequential, writes
  the answer)
- Prefill cost tracks prompt length; decode cost tracks output length
- Decode cannot be parallelized within a single request — this constraint shapes every
  optimization in this course
- The same token count can produce completely different latency profiles depending on shape

**Hook to 1.2:** Decode needs to see everything said so far, on every single step. Storing that
history rather than recomputing it is what makes decode tolerable — and it is also the thing
that quietly eats your memory. That store has a name.

---

## Lesson 1.2 — The Memory Bill

**Time:** 12 minutes | **Objective:** LO2

### Concept

Two things consume memory when a model runs, and students need to be able to price both.

**Weights** — fixed, known before you start:

```
weight bytes  =  parameter count  x  bytes per parameter
```

FP32 = 4 bytes, FP16/BF16 = 2 bytes, FP8/INT8 = 1 byte, INT4 = 0.5 bytes. Note in passing that
this is exactly the lever module 4 pulls, and move on — do not teach quantization here.

**KV cache** — grows as the conversation grows. Define it plainly first:

> During decode, the model would otherwise re-read the entire conversation from scratch for every
> single new token. Instead it keeps the intermediate results for tokens it has already seen —
> the keys and values — and reuses them. That store is the KV cache. It trades memory for a very
> large amount of repeated work.

```
KV bytes per token  =  2  x  layers  x  kv_heads  x  head_dim  x  bytes_per_element
```

The leading 2 is for K and V. Every term on the right comes out of the model's `config.json`,
which is the point — this is arithmetic a student can do before renting anything.

Then the payoff: **KV cache scales with batch size and sequence length, and weights do not.**
A model that fits comfortably at batch size 1 can fall over at batch size 32, and the failure
arrives suddenly rather than gradually.

**Close with the bandwidth insight**, which is the highest-value idea in the module:

Decode reads *every weight in the model* to produce *one token*. So decode speed on a given
machine is capped by how fast that machine can move bytes from memory:

```
ceiling in tokens/sec  ≈  memory bandwidth (bytes/sec)  ÷  weight bytes
```

This is why decode is called memory-bandwidth-bound, and why a faster CPU often changes nothing
while faster memory changes everything. Prefill, by contrast, is compute-bound — it has plenty
of arithmetic to do per byte it loads.

### Example

Price Qwen2.5-1.5B-Instruct end to end, showing every substitution. Read the terms from
`config.json` on screen rather than asserting them — the habit is the lesson.

**Content Writer: verify each of these against the actual `config.json` at authoring time and
correct the arithmetic if the model card has changed.** Expected values:

| Term | Value |
|------|-------|
| Parameters | ~1.54 B |
| Layers (`num_hidden_layers`) | 28 |
| KV heads (`num_key_value_heads`) | 2 |
| Head dim | 128 |
| Precision | FP16 → 2 bytes |

```
weights      = 1.54e9 x 2 bytes                 ≈ 3.1 GB
KV per token = 2 x 28 x 2 x 128 x 2 bytes       = 28,672 bytes  ≈ 28 KB
KV @ 4,096 tokens, batch 1                      ≈ 112 MB
KV @ 4,096 tokens, batch 32                     ≈ 3.6 GB   <- now larger than the weights
```

Two observations to draw out:

1. At batch 1 the KV cache is a rounding error next to the weights. At batch 32 it exceeds them.
   Memory planning that ignores batch size is planning for a workload nobody has.
2. `num_key_value_heads` is 2 while the model has 12 attention heads. That is grouped-query
   attention, and it is making the KV cache **6x smaller** than it would otherwise be. Define GQA
   in one sentence — several attention heads share one set of keys and values — and note that
   this design choice is why modern small models can hold long conversations at all.

Then the bandwidth estimate, which students can check against reality 20 minutes later in the lab:

```
typical laptop DDR5 bandwidth  ≈ 50 GB/s
ceiling  ≈ 50e9 / 3.1e9  ≈ 16 tokens/sec
```

Say plainly that real throughput will land *below* this — the ceiling assumes perfect memory
utilization, which nothing achieves. Getting within a factor of two of a bandwidth ceiling is
normal and good. The lab asks students to compare their measured rate against their own
calculated ceiling, so this number must be presented as a bound, never as a prediction.

### Practice

Two calculations students do themselves, answers supplied:

1. **The fit question.** You have a 16 GB GPU. You want to serve a 7B model in FP16 with batch
   size 16 at 8,192 context. Assume 32 layers, 8 KV heads, head dim 128. Does it fit? *(Work it:
   14 GB of weights alone leaves ~2 GB, and the KV cache needs roughly 8.6 GB. It does not fit —
   not close. Ask what they would change, and accept quantization, smaller batch, or shorter
   context as valid answers. This is the exact reasoning module 4 and module 7 formalize.)*
2. **The bandwidth question.** Look up your own machine's memory bandwidth, or use 50 GB/s.
   Compute your predicted decode ceiling for Qwen2.5-1.5B in FP16. Write the number down — the
   lab will test it.

### Summary

- Memory = weights (fixed) + KV cache (grows with batch size x sequence length)
- Both formulas need only `config.json` and arithmetic; no benchmark required to predict fit
- KV cache is the term that surprises people, because it is negligible at batch 1 and dominant
  at batch 32
- Decode is memory-bandwidth-bound: its speed ceiling is bandwidth ÷ weight bytes
- Prefill is compute-bound. Different phase, different bottleneck, different fix

**Hook to 1.3:** You can now predict what a machine *should* do. Next: measuring what it actually
does, in a way that survives someone else checking your work.

### Visual aid to describe

A stacked bar chart, memory on the y-axis, batch size (1, 8, 32) on the x-axis. The weights band
is identical across all three bars; the KV cache band grows until it overtakes the weights. One
horizontal dashed line marks a 16 GB VRAM ceiling, crossed by the batch-32 bar. This single image
carries LO2 better than the formulas do — describe it precisely enough that Phase 3 can render it.

---

## Lesson 1.3 — The Four Numbers

**Time:** 10 minutes | **Objective:** LO3, reinforces LO1

### Concept

Introduce the four measurements this course uses for the remaining seven modules. Each gets a
definition, the phase it belongs to, and the user-facing experience it controls:

| Metric | What it measures | Phase | What the user feels |
|--------|------------------|-------|---------------------|
| **TTFT** (time to first token) | Request sent → first token appears | Prefill | How long the screen sits blank |
| **TPOT** (time per output token) | Average gap between tokens after the first | Decode | How fast text streams |
| **Throughput** | Total tokens/sec across all concurrent requests | Both | Nothing — this is the operator's metric |
| **Latency percentiles** | p50 / p90 / p99 of end-to-end request time | Both | Whether it's reliably fast or occasionally awful |

Two points to make hard:

**TTFT and TPOT map onto prefill and decode.** That is the whole reason lesson 1.1 came first —
these are not four unrelated numbers, they are the two phases with a stopwatch on each.

**Throughput and latency are in tension, and serve different people.** A user wants low latency.
An operator wants high throughput, because throughput is what divides into the hourly bill. You
buy throughput by batching more requests together, which makes every individual request wait
longer. There is no configuration that maximizes both, and pretending otherwise is how teams ship
a server that is cheap and hated. Module 3 makes students feel this directly and module 7 puts a
dollar figure on it.

**Why percentiles, not averages.** State it bluntly: an average hides exactly the failures users
notice. Show it with numbers.

### Example

Ten request latencies, in seconds:

```
0.9  1.0  1.0  1.1  1.1  1.2  1.2  1.3  1.4  9.0
```

- Mean: **1.92 s**
- p50: **1.15 s**
- p90: **1.40 s**
- p99 (≈ worst here): **9.0 s**

The mean describes no request that actually happened — it is nearly double the typical experience
and nearly five times below the worst. Meanwhile p50 tells you the normal case and p99 tells you
what your unluckiest users get. Point out that at 1,000 requests/day, p99 is ten unhappy users
every day, not a rounding error.

Then a full worked report for a single streamed request, showing exactly what a good measurement
looks like:

```
prompt: 512 tokens, output: 128 tokens
TTFT        1.84 s
TPOT        0.094 s   (11.9 s decode / 127 tokens)
total       13.7 s
throughput  9.3 tokens/sec  (this request, decode only)
```

Walk the arithmetic explicitly — TPOT is decode time divided by tokens *after* the first, not by
all tokens. That off-by-one is the most common student error in this module and the lab repeats
the correction.

### Practice

Give students a table of 20 raw request timings and have them compute p50, p90, and p99 by hand
(sort, index, read off). No library. Doing it manually once means they will never again wonder
what a percentile actually is, and it takes about two minutes.

Follow with one judgment question: *your p50 is 1.1 s and your p99 is 9 s. Your boss asks whether
the service is fast. What do you say?* Model answer: neither number alone answers it — you need
to know what fraction of users hitting 9 s is acceptable for this product, and that's a product
decision, not an engineering one. Then investigate why the tail exists (queueing, cold cache, an
outlier request shape) rather than reporting a better-sounding average.

### Summary

- TTFT measures prefill; TPOT measures decode; together they explain the user's experience
- Throughput is the operator's metric — it divides into the bill
- Throughput and latency trade against each other; you choose a point on that curve deliberately
- Report p50/p90/p99. An average hides the tail, and the tail is what people complain about
- TPOT divides by output tokens *minus one*

**Hook to 1.4:** Enough theory. Open a terminal and find out what your own machine actually does
with this model — and whether the bandwidth ceiling you calculated in lesson 1.2 holds up.

---

## Lesson 1.4 — Lab: Where Does the Time Go?

**Time:** 13 minutes | **Objectives:** LO1, LO2, LO3 together

This lesson is mostly practice by design. Keep the concept section to three sentences and get
students to the terminal.

### Concept

The measurement discipline for this lab, stated once and reused for the rest of the course: run a
warmup pass and discard it (the first run pays for lazy loading and cold caches, and including it
poisons every number after), repeat each measurement at least three times, and record the
conditions alongside the result — model, precision, prompt length, output length, hardware. A
number without its conditions is not a measurement, it is a rumor.

### Example

Provide a short, complete, working script that streams a generation and prints TTFT, TPOT, total
time, and tokens/sec. Full source, copy-pasteable, correct on Windows, macOS, and Linux. Three
requirements on it:

- **Time the first token separately.** The streaming callback fires once for token one — that
  timestamp minus the request start is TTFT, and everything after it is decode.
- **Divide by (output tokens − 1) for TPOT.** Comment this line explicitly. It is the error
  everyone makes.
- **Warm up, then measure three times.** Print all three plus the median, so variance is visible
  rather than hidden.

Annotate the script heavily. It is reused, extended, and eventually generalized into the module 5
benchmark harness, so students should be able to read every line now rather than treating it as
a black box they will later need to modify.

### Practice

Four exercises, in order. Each produces a row in the results file.

**1 — Baseline.** Run the script as given: 128-token prompt, 128-token output. Record TTFT, TPOT,
tokens/sec. This is the number every optimization in modules 2–8 is measured against, so make
sure it's honest.

**2 — Grow the prompt (LO1).** Hold output at 128 tokens. Run with prompt lengths of 128, 512,
and 2,048 tokens. Chart TTFT and TPOT against prompt length. *Expected finding: TTFT rises
roughly with prompt length; TPOT barely moves.* Ask the student to write one sentence explaining
why, and check it against lesson 1.1.

**3 — Grow the output (LO1).** Hold the prompt at 128 tokens. Run with output lengths of 32, 128,
and 512. *Expected finding: TTFT is flat; total time rises roughly linearly with output length.*
One sentence again.

Together, exercises 2 and 3 are the empirical proof of lesson 1.1. If a student's numbers
disagree with the expected shape, that is a real finding worth chasing — supply a short
troubleshooting note covering the usual culprits (no warmup, background load, thermal throttling,
swap).

**4 — Check your arithmetic (LO2).** Compute Qwen2.5-1.5B's KV cache for your longest run using
the lesson 1.2 formula. Then compare your measured tokens/sec against the bandwidth ceiling you
calculated. Record the ratio.

Be explicit about what counts as success here: landing anywhere from roughly 30% to 90% of the
ceiling is a normal, healthy result. Being *above* your ceiling means the calculation is wrong —
most likely the parameter count or the precision. Being far below it means something else is
wrong, and the troubleshooting note applies. Students must not read "below ceiling" as failure;
the ceiling is a bound, not a target.

### Deliverable — the results file

Students create `results.md` and keep it for the whole course. Give them this exact table so
every later module can append to it without reformatting:

| Variant | Hardware | Prompt | Output | TTFT (s) | TPOT (s) | tok/s | Notes |
|---------|----------|--------|--------|----------|----------|-------|-------|
| PyTorch FP16 | CPU | 128 | 128 | | | | module 1 baseline |

State plainly that this file is a capstone deliverable and that reconstructing it in module 8
from memory is not possible. Every module from here adds rows.

### Summary

- Warm up, repeat, and record conditions — every time, for the rest of the course
- Prompt length drives TTFT; output length drives total time. You have now proven both on your
  own hardware
- Your measured tokens/sec should sit below, and within striking distance of, your calculated
  bandwidth ceiling
- The baseline in `results.md` is the reference point for all seven remaining modules

**Hook to module 2:** You now know exactly how slow this model is on your laptop and, more
usefully, *why*. The first fix is not a bigger machine. It is getting the model out of the
framework that trained it and into a runtime built to execute it — which is ONNX Runtime, and
which is the only change in module 2.

---

## Notes for Phase 3 (Content Writing)

- **Word budget.** Lessons 1.1–1.3 target 1,200–1,600 words each. Lesson 1.4 runs longer,
  1,800–2,000, because it carries the annotated script and four exercises. Total module ~6,000
  words, consistent with 45 minutes including hands-on time.
- **Verify the model numbers.** Every figure in lesson 1.2 must be checked against the live
  `config.json` for Qwen2.5-1.5B-Instruct before publishing. The formulas are stable; the
  constants are not guaranteed.
- **No attention mathematics.** Softmax, QK^T, and attention head internals are out of scope for
  this course. Students need to know *what* the KV cache holds and *how big it is*, not how
  attention computes. Every time a draft drifts toward the math, cut it.
- **Define on first use** (CLAUDE.md Rule 2): prefill, decode, KV cache, grouped-query attention,
  TTFT, TPOT, throughput, percentile, memory-bandwidth-bound, compute-bound, warmup.
- **Tone.** Assume a competent engineer who has not done this specific thing. No hype, no
  apologizing for the CPU being slow — the slowness is pedagogically useful and should be framed
  that way.
- **Callout boxes.** Use three kinds consistently across the module and the course: *Formula*
  (the two memory equations and the bandwidth ceiling), *Common mistake* (the TPOT off-by-one, the
  missing warmup, reporting a mean), and *Coming up* (the forward references to modules 2, 3, 4,
  and 7 that this module deliberately plants).

## Notes for Phase 4 (Assessment)

The module 1 quiz should be able to test, in application form rather than recall:

- Given a request shape, predict which phase dominates and which hardware change would help
- Given a `config.json` excerpt and a batch size and context length, calculate total memory and
  answer a fit question
- Given a list of raw latencies, compute p50/p90/p99 and interpret the gap between them
- Given a student's measured tokens/sec and a stated memory bandwidth, judge whether the result is
  plausible — including a deliberately impossible case that is *above* the ceiling, which should
  be diagnosed as a calculation error rather than a great result

## Open items

- **Memory bandwidth lookup is a friction point.** Students on Apple Silicon, Windows laptops, and
  Linux desktops all find this number differently, and some will not find it at all. Phase 3
  should supply a short lookup table of common configurations (Apple M-series, DDR4-3200,
  DDR5-5600) so nobody stalls mid-lab. Fall back to 50 GB/s.
- **Runtime risk in exercise 2.** A 2,048-token prompt on a slow CPU may take longer than the lab
  slot allows. Phase 3 should time this on a low-end machine and, if needed, drop the largest
  prompt to 1,024 tokens or provide reference output so a student can complete the analysis while
  their own run finishes in the background.
