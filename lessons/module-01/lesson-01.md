# Lesson 1.1 — Two Phases, Not One

**Module 1: Inference Fundamentals and Metrics** · 10 minutes · CPU

---

## Introduction

You have used a language model. You typed something, waited, and text appeared. If someone asked
you why it took as long as it did, you would probably say the model is big, or the server was
busy, and leave it there.

That answer is not good enough to optimize anything. Over the next seven modules you are going to
make this model roughly ten times faster and deploy it four different ways, and every one of those
improvements attacks a specific part of the process. So the first job is to stop seeing generation
as one thing that takes a while, and start seeing it as two very different things that happen
back to back.

Once you can tell them apart, you will be able to look at any slow deployment and say which half
is slow — which is most of the way to knowing what to do about it.

## The two phases

Generating a response has two phases with completely different performance characteristics.

**Prefill** is when the model reads your prompt. Every token in the prompt goes through the model
together, in a single pass. If your prompt is 2,000 tokens long, all 2,000 are processed at once.
This is a large amount of arithmetic happening in parallel, and computers are good at that.

The cost of prefill scales with **prompt length**.

**Decode** is when the model writes the answer. It produces one token, then uses that token to
help produce the next one, then uses both to produce the third, and so on. Each token requires a
full pass through the entire model to produce that single token.

The cost of decode scales with **output length**.

Here is the sentence worth memorizing:

> Prefill is a sprint through a lot of work at once. Decode is a long walk where you do a small
> amount of work over and over, and you cannot skip ahead.

## Why the difference exists

The asymmetry comes from one fact: **prefill knows all its inputs in advance, and decode does
not.**

When the model reads your prompt, every token is already sitting there. Nothing about token 500
depends on the model's opinion of token 499 — they were both written by you before the request
started. So the model can process all of them simultaneously.

When the model writes the answer, it cannot produce the fifth token until the fourth exists,
because the fourth token is part of the input that determines the fifth. There is nothing to
parallelize. The work has to happen in order, one step at a time.

Parallelism is available in one phase and structurally unavailable in the other. That single
fact drives almost every technique in this course.

> **⚠️ Common mistake: "long prompts are slow"**
>
> Long prompts are slow *to start*. They often barely affect what happens after the first token
> appears. A 2,000-token prompt with a 20-token answer and a 20-token prompt with a 2,000-token
> answer both move about 2,000 tokens, but they behave nothing alike — and they need opposite
> fixes.

## What this looks like in practice

Two requests, same model, same hardware:

| Shape | Prompt | Output | Where the time goes |
|---|---|---|---|
| Summarization | 2,000 tokens | 100 tokens | Prefill-dominated |
| Chat reply | 30 tokens | 500 tokens | Decode-dominated |

Now think about how each one *feels* to the person waiting.

The **summarization request** sits still. The user submits a long document and the screen shows
nothing for a while, because the model is working through 2,000 tokens of prompt. Then the summary
appears quickly, because 100 tokens of output is not much decoding.

The **chat reply** starts almost immediately — 30 tokens of prompt is nothing to prefill — and
then trickles out word by word for a while, because 500 tokens of decode takes 500 sequential
steps.

Same rough token count. Opposite experience. And critically: if you wanted to improve the first
one, you would need faster arithmetic. If you wanted to improve the second, you would need faster
memory. Those are different pieces of hardware and different techniques, and picking the wrong one
means doing a lot of work for no result.

That is why this distinction is the first thing in the course.

## Practice

For each request shape below, decide whether it is prefill-dominated or decode-dominated. Then
predict whether it would benefit more from a faster processor or from faster memory.

Write your answers down before reading the next section.

1. **RAG question-answering** — 4,000 tokens of retrieved context, 150-token answer
2. **Code autocomplete** — 500 tokens of file context, 15-token completion
3. **Story generation** — 40-token prompt, 1,500-token output
4. **Classification** — 200-token document, output is a single token: `spam` or `not spam`

### Answers

**1. RAG question-answering — prefill-dominated.** Four thousand tokens of context is a lot to
read, and 150 tokens is a short answer. Most of the wall-clock time is spent before the first
token appears. Faster arithmetic helps.

**2. Code autocomplete — prefill-dominated,** though both numbers are small. Five hundred tokens
in, fifteen out. The interesting thing here is that the whole request is short, so the user is
sensitive to *any* delay — autocomplete that takes two seconds is useless even though two seconds
is fast for a language model.

**3. Story generation — decode-dominated, heavily.** Forty tokens of prompt is nothing. Fifteen
hundred sequential decode steps is the entire cost. Faster memory helps; a faster processor
mostly will not.

**4. Classification — almost pure prefill.** Two hundred tokens in, one token out. There is
essentially no decode phase at all.

Number four is worth pausing on. A classification workload is a completely different animal from
a chat workload, even though both use "a language model." It has no meaningful decode phase, which
means most of the optimizations you will learn for chat do nothing for it — and some techniques
that are unimpressive for chat are excellent for it.

We will come back to this in module 2, when you meet an engine that happens to be very good at
exactly this shape.

> **📌 Coming up**
>
> In module 4 you will make the model four times smaller and watch decode speed up dramatically —
> while prefill barely moves. When that happens, it will not be a mystery. It will be this lesson.

## Key takeaways

- Generation has two phases: **prefill** reads the prompt in parallel, **decode** writes the
  answer one token at a time
- Prefill cost tracks **prompt length**; decode cost tracks **output length**
- Decode cannot be parallelized within a single request, because each token depends on the one
  before it
- The same total token count can produce completely different latency profiles depending on shape
- Prefill-heavy and decode-heavy workloads need different fixes — identify which you have before
  you optimize

## What's next

Decode has to see everything said so far, on every single step. If the model genuinely re-read the
entire conversation from scratch each time, decode would be far slower than it is. It does not —
it keeps the intermediate results and reuses them.

That store is what makes decode tolerable. It is also the thing that quietly consumes your memory,
and in the next lesson you will learn to price it before you rent anything.
