# Lesson 4.4 — Lab: Shrink It and Prove It

**Module 4: Quantization** · 13 minutes · CPU

---

## Introduction

Two measurements, not one.

Everyone measures the speedup. It is easy, it is satisfying, and it produces a number you want to
share. Far fewer people measure the quality cost, because it takes deliberate effort and the
result is often unwelcome.

This lab does both. The second half is what makes the first half trustworthy.

## How to evaluate quality

**Perplexity is a smoke test, not an answer.**

Perplexity measures, roughly, how surprised the model is by text it should find unsurprising.
Lower is better. It is cheap to compute and it will catch catastrophic damage immediately.

Its limitation: it measures *language modelling on a text sample*, not whether the model can still
do your job. A model can hold perplexity nearly constant while losing the ability to follow a
format or complete a chain of arithmetic. Use perplexity to catch disasters quickly; do not use it
to make a decision.

**Task evaluation is the real answer.**

Fix a set of prompts. Run them through every variant. Score the outputs with a consistent rule.
Compare.

The prompt set has to exercise what your deployment actually needs — which is why the fixture for
this lab is deliberately structured rather than arbitrary.

## The evaluation set

Thirty prompts, three categories of ten, supplied as `eval-prompts.json`:

**10 factual recall** — short, checkable answers.
*"What is the capital of Australia?"* → `Canberra`. Scored by exact match on the key term.

**10 instruction-following** — format compliance.
*"Reply with valid JSON containing keys 'name' and 'year'."* → scored by whether the output parses
and has the right keys. *"Answer in exactly three words."* → scored by word count.

**10 multi-step reasoning** — small arithmetic and logic problems.
*"A shop sells pens at 3 for £2. How much for 12 pens?"* → `£8`. Scored by exact match on the
final number.

> **Why three categories?**
>
> If the evaluation contained only factual recall, INT4 would look free — recall is the robust
> case. The reasoning subset is where the cost shows up.
>
> **Building an evaluation that is capable of detecting a problem is the professional skill on
> display here.** An eval that always passes tells you nothing.

Each prompt ships with an expected answer and a scoring rule simple enough to apply consistently.
`score_eval.py` runs the set and produces the table.

## Exercise 1 — Quantize

Produce INT8 and INT4 GGUF variants of Qwen2.5-1.5B using the commands from lesson 4.3.

Record, for each: **conversion wall time** and **resulting file size**.

```
FP16 baseline    3.08 GB
Q8_0             ______ GB     conversion time ______
Q4_K_M           ______ GB     conversion time ______
```

Compare the actual sizes against the theoretical 1.54 GB and 0.77 GB. The gap is the metadata and
higher-precision layers from lesson 4.2, made visible.

> **⚠️ GGUF is a CPU format. You will need a second variant for deployment.**
>
> This lab uses GGUF because you are on a laptop and llama.cpp is the right tool there. But GGUF is
> not what vLLM serves — and vLLM is the server you containerize in module 6 and deploy in modules
> 7 and 8.
>
> **The format and the engine are a pair:**
>
> | Engine | Quantization format | Where it appears in this course |
> |---|---|---|
> | llama.cpp | GGUF | Modules 4–5, CPU labs |
> | vLLM | AWQ or GPTQ | Modules 6–8, GPU deployment |
> | ONNX Runtime | its own INT8 quantization | Module 2 |
>
> **You do not need to produce the AWQ variant now.** AWQ quantization itself requires a GPU to
> run, and you will have one in module 6 — lesson 6.4's lab opens with the conversion step.
>
> What matters here is that you understand the pairing, because "I quantized the model" is
> incomplete information. The right question is always **quantized to what format, for which
> engine.**

## Exercise 2 — Measure the gain

Run the **module 1 benchmark script, unchanged** — same warmup discipline, same repeats — against
FP16, INT8, and INT4.

Record TTFT, TPOT, tokens/sec, load time, and file size. Add three rows to `results.md`.

Then compare each measured rate against the ceiling you calculated in lesson 4.1's practice:

```
              ceiling      measured     ratio
FP16          16 tok/s     ______       ______
INT8          32 tok/s     ______       ______
INT4          65 tok/s     ______       ______
```

Same reading rule as module 1: **0.3 to 0.9 is healthy. Above 1.0 means your arithmetic is wrong.**

And check the headline number against lesson 4.1's stated expectation: your INT4 speedup over FP16
should land somewhere around **2.5× to 3.5×**. If it did, the theory held.

## Exercise 3 — Measure the cost

Run all 30 evaluation prompts through all three variants. Score them.

```bash
python score_eval.py --model qwen-f16.gguf   --out eval-fp16.json
python score_eval.py --model qwen-q8.gguf    --out eval-int8.json
python score_eval.py --model qwen-q4.gguf    --out eval-int4.json
python score_eval.py --report eval-*.json
```

Produce the table:

| Variant | Factual /10 | Instruction /10 | Reasoning /10 | Total /30 |
|---|---|---|---|---|
| FP16 | | | | |
| INT8 | | | | |
| INT4 | | | | |

**Expected shape:** factual scores hold nearly constant. Instruction-following slips slightly.
Reasoning drops most, and INT4 drops more than INT8.

> **Read this carefully**
>
> You are measuring the **magnitude** of degradation on your own model. You are not trying to
> reproduce a specific number.
>
> If your reasoning scores do not drop, that is a legitimate result worth reporting — not a failed
> lab. Small evaluation sets are noisy, and ten reasoning prompts is a small set. Note it and move
> on.
>
> What you should *not* do is conclude from a single reading of a few outputs that everything is
> fine. That is exactly the mistake this exercise exists to prevent.

## Exercise 4 — Make the call, twice

### Scenario A: a customer-facing chatbot

Interactive. Users wait for responses. Wrong answers reach customers.

Which variant would you deploy? Write two sentences citing **your own numbers** for both speed and
quality.

### Scenario B: an offline summarization pipeline

Ten thousand documents processed overnight. Nobody is waiting. Compute cost matters. Outputs are
reviewed before use.

Which variant now? And why?

<details>
<summary>Discussion</summary>

You should reach **different answers**, and that is the entire point of the pairing.

Scenario A weighs quality heavily — a wrong answer reaches a customer, and the latency benefit of
INT4 over INT8 may not be worth a measurable drop in reasoning accuracy. Many people land on INT8
as the balance point.

Scenario B has no latency requirement and a large volume, so throughput per unit of compute
dominates. INT4's speed advantage compounds across ten thousand documents, and the review step
catches errors. INT4 is often the right call.

**Same model, same measurements, opposite conclusions**, because the use case is different.

There is no "best variant" — there is a best variant *for a stated purpose*. This reasoning is
the capstone's decision memo in miniature, and the capstone is graded on exactly this: not which
option you chose, but whether the choice follows from numbers you took.
</details>

## What good looks like

A weak justification:

> *INT4 is much faster and the quality is basically the same, so we should use it.*

A strong one:

> *Recommend INT8 for the chatbot. INT4 is 2.9× faster than FP16 versus INT8's 1.8×, but INT4 lost
> 3 of 10 reasoning prompts against INT8's 1, and this product answers questions where a wrong
> calculation is user-visible. INT8's 1.8× speedup already brings TPOT to 52 ms, which is below
> our 80 ms streaming target, so the extra speed buys nothing we need.*

The second one cites specific measurements, connects them to a stated requirement, and explains
why the discarded option was discarded. That is the standard.

## Key takeaways

- You measured both what quantization **gained** and what it **cost** — most people only measure
  the gain
- **Perplexity catches catastrophes; task evaluation informs decisions**
- Quality loss is uneven: reasoning degrades before instruction-following, which degrades before
  fluency
- **Fluent output is not evidence of preserved capability**
- Real file sizes exceed theoretical ones, and you have seen by how much
- The right variant depends on the use case — two engineers can choose differently and both be
  right, if both measured

## What's next

You now have five variants and a pile of numbers gathered slightly differently each time — some
with warmup, some at different prompt lengths, some on a busy machine.

Module 5 turns that into a benchmark you would be willing to defend in front of someone who
disagrees with your conclusion, and teaches you to read one to find what is actually limiting you.
