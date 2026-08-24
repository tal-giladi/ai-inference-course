# Lesson 8.5 — The Capstone Brief

**Module 8: Cloud Deployment and Capstone** · 10 minutes

---

## Introduction

The capstone is not a new project. It is a synthesis of work you have already done, plus one clean
deployment and one page of writing.

Most of the effort is behind you: modules 1–5 produced the variant benchmarks, modules 6–8 produced
the deployment measurements and the cost table. What remains is deploying your chosen configuration
properly and explaining why you chose it.

Read this now, while you can still fix gaps.

## What is being tested

> **The capstone does not test whether you picked the option the instructor had in mind.**
>
> It tests whether your reasoning is supported by measurements you took.
>
> **Two students who choose differently can both score full marks.** A student who chooses the
> option an expert would pick, with no evidence, does not.

That framing is deliberate, and it reflects how this work actually goes. There is no universally
correct engine, quantization level, or deployment target. There is a defensible choice for a stated
situation, and the defence is the skill.

## The scenario

You are deploying an internal document-assistant for a mid-sized company.

- **Traffic:** roughly 2,000 requests per weekday, concentrated between 09:00 and 17:00 in one time
  zone. Near zero overnight and at weekends
- **Shape:** prompts average 600 tokens (retrieved document context), outputs average 250 tokens
- **Latency requirement:** p99 under 8 seconds end to end. First-token latency under 3 seconds is
  strongly preferred, because the interface streams
- **Quality requirement:** the assistant answers questions about documents and occasionally does
  small calculations from tables. Wrong numbers are worse than slow answers
- **Budget:** under $400/month, all in
- **Constraint:** documents are internal but not regulated. Cloud deployment is permitted

The scenario is constrained on purpose. It has enough detail that some options are clearly wrong
and enough ambiguity that several are defensible.

## The four deliverables

### 1. A working endpoint

Deployed to a target you choose, reachable, with monitoring attached.

**Acceptance:** a URL that answers a request, and the six-panel dashboard screenshot from lesson
8.4 showing real data.

### 2. A results table

Benchmark numbers for every variant you built in modules 1–5 and every target you deployed to in
modules 6–8.

**Acceptance:** a stated workload shape, percentiles rather than means, conditions recorded, and
the method described. This is the standard from module 5, lesson 5.1 — a skeptic should be able to
reproduce it.

### 3. A cost model

Dollars per million tokens for your chosen deployment at three utilization levels, compared against
a commercial API.

**Acceptance:** the module 7 formula applied correctly, **using your own measured throughput**, with
the utilization estimate derived from the scenario's traffic figures. Show the arithmetic.

### 4. A one-page decision memo

Which engine, which quantization, which deployment target, and why.

**Acceptance:** **every claim points at a number in your results table.**

## What "defended with numbers" looks like

Weak:

> *We chose INT4 on a serverless endpoint because it's fast and cost-effective, and quantization is
> standard practice for production deployments.*

Nothing there is checkable. It would read identically if the author had measured nothing.

Strong:

> *Recommend INT8 on a scale-to-zero endpoint with a warm minimum of one during business hours.*
>
> *INT8 rather than INT4: INT4 gave 2.9× over FP16 versus INT8's 1.8× (results table, chat shape),
> but lost 3 of 10 reasoning prompts against INT8's 1 (module 4 evaluation). The scenario states
> wrong numbers are worse than slow answers, and the assistant does arithmetic from tables. INT8's
> TPOT of 41 ms already puts a 250-token response at 10.3 seconds of decode — wait, that exceeds
> the 8-second p99 requirement, so we size up the instance rather than quantizing harder.*
>
> *Warm minimum of one: traffic is 8 hours × 5 days = 40 of 168 weekly hours, so utilization is
> ~24%. Pure scale-to-zero would give the first user each morning a 155-second cold start (measured,
> module 7 lesson 7.3), violating the 3-second TTFT preference. A warm minimum during business hours
> costs $X/month (cost model row 2) and stays inside the $400 budget.*

The second one cites specific measurements, ties them to specific requirements from the scenario,
notices a conflict and resolves it, and explains why the rejected option was rejected.

Note that it also **changes its mind mid-paragraph** when the arithmetic does not support the
initial instinct. That is not a flaw in the memo — it is the memo doing its job.

## Rubric

| Deliverable | Weight | What earns full marks |
|---|---|---|
| Working endpoint | 20% | Reachable, monitored, dashboard populated |
| Results table | 25% | Complete, correct method, stated conditions, percentiles |
| Cost model | 25% | Correct formula, own throughput, utilization derived from the scenario |
| Decision memo | 30% | Every claim traceable to a number; conflicts identified and resolved |

The memo carries the most weight because it is the thing that is hard, and the thing you will
actually do professionally.

## Check your results file now

> **⚠️ Do this before you leave this lesson**
>
> Open `results.md` and check for gaps.
>
> Reconstructing missing measurements at submission time means redoing labs — and from module 6
> onward, **re-renting GPUs**. That costs money and time you did not plan for.
>
> Specifically confirm you have: the module 1 CPU baseline, the tuned ONNX row, the vLLM row, INT8
> and INT4 rows with their quality-evaluation scores, the module 6 GPU container row, both module 7
> endpoint rows with cold-start measurements, and the module 8 production row.

If something is missing, note it now and decide whether to re-measure it or to state the gap
explicitly in your submission. **An acknowledged gap is far better than a fabricated number**, and
a memo that says "we did not measure X, so this recommendation assumes Y" is a stronger document
than one that quietly invents it.

## Course close

You started eight modules ago by running a model on a laptop and timing it with a stopwatch.

You can now measure inference properly — TTFT, TPOT, throughput, percentiles — and say what each
one tells you. You can predict whether a model fits on hardware you have not rented. You can export
a model to a portable runtime, quantize it and prove what that cost, serve it with continuous
batching, deploy it to four kinds of target, and calculate what any of it costs per million tokens.

**These skills transfer directly.** The model was 1.5 billion parameters because laptops are small.
Every technique here applies unchanged to a 70B model on serious hardware — and the arithmetic from
module 1 is exactly how you will size it. The formulas do not care how big the model is.

### What this course deliberately left out

These are the natural next questions:

- **Training and fine-tuning.** This course was entirely about running models that already exist.
  Adapting a model to your domain is a different discipline — start with LoRA and parameter-efficient
  fine-tuning. Before you do, read `assets/case-study-finetuning-vs-fewshot.md`: a real fine-tuning
  attempt that collapsed on 10 rows of data, why it collapsed, and why few-shot prompting — no
  training at all — turned out to be the fix. It also draws the line between this course's
  quantization (shrinking a finished model to serve it) and the quantized *loading* techniques
  fine-tuning uses (fitting a model in memory to train it) — same idea, two different jobs
- **Multi-GPU and tensor parallelism.** When the model does not fit on one card, it gets split
  across several. Module 1's memory arithmetic is what tells you when you have reached this point
- **Speculative decoding.** A small model drafts several tokens, a large model verifies them in one
  pass. It attacks decode's sequential bottleneck directly — module 1, lesson 1.1's structural
  constraint — and is one of the more interesting recent developments
- **Structured output and constrained generation.** Forcing valid JSON or a specific grammar by
  restricting what the model is permitted to produce at each step
- **Multi-model routing.** Sending easy requests to a cheap model and hard ones to an expensive
  one, which is largely an economics problem built on the cost arithmetic from module 7

Each of those is a sensible next thing to read. All of them assume what you now know.

## Key takeaways

- The capstone is a **synthesis** of work already done, plus one clean deployment and a memo
- Four deliverables: **working endpoint, results table, cost model, decision memo**
- **Graded on evidence, not on which option you chose**
- Every claim in the memo must point at a number you measured
- **Check `results.md` for gaps now** — re-measuring later costs GPU rental
- An acknowledged gap beats a fabricated number
