# Module 5 — Benchmarking and Performance Tuning

**Module plan — Phase 2 (Module Architecture)**

**Duration:** 45 minutes | **Hardware:** CPU only, no spend | **Prerequisites:** Modules 1–4

---

## Module Purpose

Students arrive with five variants and a results file assembled slightly differently each time.
This module makes the measurement itself rigorous, then teaches them to read the result.

Two skills, in order. **Producing a benchmark someone else would believe** — controlled workload,
warmup, repetition, percentiles, stated conditions. And **reading one to find the bottleneck** —
given a saturation curve and a set of counters, naming which resource is the limit and what
single change would move it.

This module closes Part One. It is also the last module before students start spending money, and
that is not a coincidence: the benchmark built here is what makes the module 7 cost comparison
meaningful and the capstone's decision memo defensible. Numbers gathered casually cannot support
a recommendation.

## Module Learning Objectives

- **LO1** — Design a benchmark with a realistic workload shape, a warmup phase, and enough runs to
  report percentiles rather than a single lucky number.
- **LO2** — Generate load at controlled concurrency and produce a saturation curve for a serving
  setup.
- **LO3** — Diagnose which resource — compute, memory bandwidth, memory capacity, or the network —
  is limiting a given deployment, and name the specific change that would move it.

## Lesson Sequence

| # | Lesson | Time | Serves | Depends on |
|---|--------|------|--------|-----------|
| 5.1 | What Makes a Benchmark Trustworthy | 12 min | LO1 | Modules 1–4 |
| 5.2 | Load and the Saturation Curve | 11 min | LO2 | 5.1, module 3 lesson 3.4 |
| 5.3 | Finding the Bottleneck | 10 min | LO3 | 5.2 |
| 5.4 | Lab — The Comparison Table | 12 min | LO1, LO2, LO3 | all |
| | **Total** | **45 min** | | |

Module 3's lab already had students draw a throughput-versus-concurrency curve and mark its knee.
Lesson 5.2 names that object, formalizes it, and adds the vocabulary. Phase 3 should explicitly
call back to the chart students already made rather than presenting it as new.

---

## Lesson 5.1 — What Makes a Benchmark Trustworthy

**Time:** 12 minutes | **Objective:** LO1

### Concept

Open with the standard: **a benchmark is trustworthy when someone who distrusts your conclusion
can reproduce it and get the same answer.** Everything in the lesson follows from that.

The five requirements, each with the specific failure it prevents:

- **Warmup, discarded.** The first run pays for lazy loading, cold caches, JIT compilation, and
  memory allocation. Including it makes every optimization look better than it is, because the
  baseline absorbed the startup cost. Students met this in module 1; here it becomes a rule.
- **Repetition, with variance reported.** One run measures one run. Report the median and the
  spread. If runs vary by 20%, that variance *is* the finding, and reporting only the best number
  is the most common form of accidental dishonesty in performance work.
- **A stated workload.** "It does 40 tokens per second" is meaningless without prompt length,
  output length, concurrency, and precision. Module 1 established that request shape changes
  everything; a number without its shape is unusable.
- **Controlled conditions.** Same machine, no background load, plugged in, thermal state
  considered. Laptops throttle, and a long benchmark can measure the cooling system rather than
  the model.
- **Reported percentiles.** From module 1, lesson 1.3, now non-negotiable.

**Then the requirement that is specific to this domain and most often missed: workload shape must
match reality.** A summarization workload (2,000 in, 100 out) and a chat workload (30 in, 500 out)
stress opposite parts of the system. Benchmarking one and deploying the other produces a
confidently wrong capacity plan. Fix at least two shapes and hold them constant across every
comparison — which is what the lab does.

**Anti-patterns worth naming explicitly**, because students will encounter them in vendor
material:

- Reporting best-of-N instead of the median
- Benchmarking at concurrency 1 and extrapolating to production
- Comparing across different hardware, precisions, or prompt lengths without saying so
- Reporting a mean latency with no tail
- Measuring a model that was already warm against a competitor that was not

### Example

Show two reports of the same experiment side by side. The first is what students would have
written in module 1: *"ONNX is 1.8x faster."* The second is a proper report:

```
Model      Qwen2.5-1.5B-Instruct
Hardware   [CPU model], [n] physical cores, [x] GB RAM
Workload   prompt 512 tok, output 128 tok, concurrency 1
Method     3 warmup runs discarded, 10 measured runs

Variant          TTFT p50   TPOT p50   tok/s median   tok/s range
PyTorch FP16       1.84 s     0.094 s      10.6        10.1-10.9
ONNX FP16          1.21 s     0.052 s      19.2        18.7-19.6
```

Ask the students what the second report lets them do that the first does not: check whether the
comparison was fair, judge whether the difference exceeds the noise, reproduce it, and apply it to
their own workload shape. The first report is a claim; the second is evidence.

### Practice

**Critique exercise** — the most efficient way to teach this. Give students four flawed benchmark
claims and ask what is missing or misleading in each:

1. *"Our engine achieves 3,000 tokens/sec."* — No concurrency, no shape, no hardware, no
   precision. Almost certainly aggregate throughput at high concurrency quoted as if it were
   single-request speed.
2. *"INT4 was 4.2x faster in our test."* — Faster at what? Almost certainly a decode-heavy shape;
   also suspiciously above the theoretical ceiling, which suggests a warmup problem in the
   baseline.
3. *"Average latency is 800 ms."* — No tail. Could be a p99 of 12 seconds.
4. *"We ran each configuration once and picked the winner."* — No repetition, no variance; the
   difference may be entirely noise.

Then constructive: give students a scenario (an internal chat assistant, ~40 concurrent users,
short prompts, long answers) and have them specify the benchmark — workload shapes, concurrency
levels, metrics, run counts. Supply a model answer.

### Summary

- A benchmark is trustworthy if a skeptic can reproduce it
- Warm up and discard; repeat and report variance; state the workload and the conditions
- Report percentiles, never a bare mean
- Workload shape must match what you will actually deploy — pick shapes deliberately and hold them
  fixed across comparisons
- A number without its conditions is a claim, not evidence

**Hook to 5.2:** Everything so far measures one request at a time. Servers are judged under load,
and load reveals a shape that a single-request measurement cannot.

---

## Lesson 5.2 — Load and the Saturation Curve

**Time:** 11 minutes | **Objective:** LO2

### Concept

Call back to module 3 explicitly: students already produced this curve and marked its knee. Now
name the parts.

**Load generation.** A client that issues requests at controlled concurrency — N requests in
flight at all times — rather than as fast as possible. Two points to make:

- **Closed-loop versus open-loop.** Closed-loop holds N in flight, sending a new request when one
  returns; it cannot overload the server because it self-throttles. Open-loop sends at a fixed
  rate regardless; it can overload the server, which is how you discover what overload looks like.
  Closed-loop measures capacity; open-loop measures behaviour past capacity. This course uses
  closed-loop, and students should know why the distinction exists.
- **Client-side bottlenecks are real.** A single-threaded Python client can become the limit
  before the server does, and the resulting curve looks exactly like server saturation. State the
  check: if throughput plateaus while the server reports idle capacity and low queue depth,
  suspect the client.

**The saturation curve.** Sweep concurrency and plot throughput and latency together. Three
regions:

- **Underloaded** — throughput rises nearly linearly with concurrency; latency barely moves.
  The machine has spare capacity
- **The knee** — throughput growth flattens. Latency begins climbing. This is capacity
- **Saturated** — throughput is flat or falling; latency rises steeply, roughly linearly with
  concurrency, because requests are queueing. Adding load past this point buys nothing and costs
  every user

**The operational rule to give them:** run at or slightly below the knee. Past it you pay in
latency for throughput you are not receiving. Note that this is exactly the tension from module 1
lesson 1.3, now with a picture and a number attached.

**Why latency rises past the knee** deserves one sentence of mechanism: requests spend increasing
time waiting rather than being served. Queue depth, which students watched in module 3, is the
direct evidence.

### Example

A full worked saturation curve using the shape from module 3's lab, with a table and the chart:

| Concurrency | Throughput (tok/s) | p50 (s) | p99 (s) | Queue depth |
|---|---|---|---|---|
| 1 | 19 | 6.7 | 6.9 | 0 |
| 5 | 78 | 8.1 | 9.4 | 0 |
| 10 | 121 | 10.6 | 14.2 | 1 |
| 25 | 148 | 21.4 | 38.1 | 9 |
| 50 | 152 | 42.8 | 79.5 | 28 |

**Content Writer: replace these with numbers actually measured on the reference machine.** The
shape is what must be preserved — throughput flattening between 10 and 25 while latency roughly
doubles, and queue depth going from zero to large at the same point.

Read the table aloud in the lesson: throughput gains 27 tokens/sec between concurrency 10 and 25
(a 22% improvement) while p50 latency doubles and p99 nearly triples. That is a bad trade for an
interactive product and an acceptable one for a batch job. The knee sits near concurrency 10–15.
Note that queue depth crossing from 0 to non-zero is the cleanest single indicator of the knee.

### Practice

1. **Find the knee.** Give a table of concurrency, throughput, and p99. Students identify the knee
   and justify it in one sentence.
2. **Choose an operating point.** Same table, two requirements: (a) p99 must stay under 15
   seconds; (b) maximize throughput, latency irrelevant. Different answers, and the point is that
   the curve does not choose for you — the requirement does.
3. **Diagnose a suspicious curve.** *Throughput plateaus at concurrency 8 and never rises, but the
   server reports queue depth 0 and low utilization throughout.* Answer: the client is the
   bottleneck, not the server. The server is never given more than 8 concurrent requests.

### Summary

- Load generators hold a fixed number of requests in flight; closed-loop self-throttles, open-loop
  can overload
- The saturation curve has three regions: underloaded, knee, saturated
- The knee is capacity; queue depth leaving zero is the clearest sign of it
- Past the knee, extra load buys latency for everyone and throughput for no one
- Verify the client is not the bottleneck before believing a plateau

**Hook to 5.3:** You can now see *that* you are limited. The next question — which is the one that
tells you what to do — is by what.

---

## Lesson 5.3 — Finding the Bottleneck

**Time:** 10 minutes | **Objective:** LO3

### Concept

Four candidates. For each: what it looks like, how to confirm it, and what to do — the whole
lesson is one diagnostic table plus the reasoning behind it.

| Bottleneck | Symptoms | Confirm by | Fix |
|---|---|---|---|
| **Memory bandwidth** | Decode slow, TPOT high; throughput near the calculated ceiling; extra cores change nothing | Compare measured tok/s to bandwidth ÷ weight bytes | Quantize (module 4); use a smaller model; move to higher-bandwidth hardware |
| **Compute** | Prefill slow, TTFT high on long prompts; processor fully utilized; scales with core count | Watch utilization during prefill; vary prompt length | Faster processor or GPU; better kernels; shorter prompts |
| **Memory capacity** | Low concurrency ceiling; KV cache utilization at 100%; requests queue while compute idles; OOM at higher batch | Watch KV cache utilization and queue depth together | Quantize; reduce max model length; reduce max concurrent sequences; more VRAM |
| **Network / client** | Throughput plateaus with server idle and queue depth zero; latency includes unexplained gaps | Compare client-measured and server-measured latency | More client concurrency; multiple client processes; check payload sizes and locality |

**The reasoning to teach, not just the table:** each bottleneck has a signature in *which* metric
is bad. Memory bandwidth shows up in TPOT. Compute shows up in TTFT. Memory capacity shows up in
queue depth with idle compute. Network shows up as a gap between what the client and the server
each think happened. Students already have all four metrics from module 1, which is the payoff for
that module's insistence on measuring separately.

**Rank the levers**, since students now have all of them:

1. **Quantization** — usually the largest single win for decode; also frees memory. Module 4
2. **Batching configuration** — large throughput gains at concurrency; costs latency. Module 3
3. **Engine choice** — matching the engine to the workload can be a step change in either
   direction. Modules 2 and 3
4. **Session and thread tuning** — real, but usually tens of percent rather than multiples.
   Module 2

State the ordering rule plainly: **measure first, then apply the lever that matches the
bottleneck you found.** Applying lever 4 to a memory-bandwidth problem is a day of work for
nothing, and it is the most common way engineers waste time in this area.

### Example

Three short diagnostic cases, each with numbers, each worked through to a specific recommendation:

1. **Serving a 7B model in FP16 on a 16 GB GPU.** Throughput plateaus at concurrency 4. KV cache
   utilization 100%, GPU compute utilization 35%, queue depth 12. *Diagnosis: memory capacity.
   Weights consume 14 of 16 GB, leaving almost nothing for cache. Fix: quantize to INT8 or INT4,
   freeing 7–10 GB for cache. Expect a large concurrency gain and a modest per-request speedup.*
2. **A CPU deployment.** TPOT is 95 ms, measured throughput 10.5 tok/s, calculated bandwidth
   ceiling 16 tok/s, all cores at 40%. *Diagnosis: memory bandwidth, at 66% of ceiling — normal
   and healthy. Fix: quantization is the only meaningful lever; more cores will not help. Set
   expectations rather than chasing it.*
3. **A GPU deployment behind a load generator.** Throughput flat at 140 tok/s from concurrency 8
   upward. Server reports queue depth 0, GPU utilization 45%. *Diagnosis: the client. The server
   is never receiving more than 8 concurrent requests. Fix: more client workers, then re-run the
   sweep.*

Case 2 is the important one pedagogically: **the correct action is sometimes "nothing is wrong."**
Students need to be able to recognize a healthy system and stop optimizing.

### Practice

Four scenarios in the same format, students diagnose and prescribe. Include one where the answer
is "this is performing as expected, stop tuning," and one where two bottlenecks are plausible and
the correct answer is naming the measurement that would distinguish them.

### Summary

- Four bottlenecks — memory bandwidth, compute, memory capacity, client/network — each with a
  distinct metric signature
- TPOT points at bandwidth; TTFT points at compute; queue depth with idle compute points at
  capacity; a client/server latency gap points at the client
- Levers ranked: quantization, batching config, engine choice, session tuning
- Match the lever to the measured bottleneck; never optimize before diagnosing
- Recognizing a healthy system is a skill — sometimes the answer is that nothing is wrong

**Hook to 5.4:** Every technique from Part One is now in hand. Measure them all properly, in one
table, and get the artifact that Part Two deploys and the capstone argues from.

---

## Lesson 5.4 — Lab: The Comparison Table

**Time:** 12 minutes | **Objectives:** LO1, LO2, LO3

### Concept

Two sentences: students are building the benchmark harness they will use for the rest of the
course, and its output is a capstone deliverable. Then straight to work.

### Example

Supply a benchmark harness that generalizes the module 1 script. Requirements, since students
extend it in module 7 and run it against remote endpoints in module 8:

- Takes a **target** — a local model or an HTTP endpoint — so the same harness measures a laptop
  and a cloud endpoint without modification. This matters: module 8 compares them directly, and
  the comparison is only valid if the measurement is identical
- Takes a **workload shape** (prompt length, output length) and a **concurrency level**
- Runs warmup, discards it, then runs a specified number of measured requests
- Reports TTFT, TPOT, throughput, and p50/p90/p99, plus the spread across runs
- Emits a markdown table row ready to paste into `results.md`
- Records the conditions alongside the numbers, automatically — students should not be able to
  produce a number without its context

That last requirement is a design decision worth stating in the lesson: the harness makes the
right thing the easy thing.

### Practice

**1 — Two workload shapes, all variants.** Run the harness across every variant built so far —
PyTorch FP16, ONNX FP16 tuned, vLLM FP16, INT8, INT4 — under both:

- **Summarization shape:** 2,000-token prompt, 100-token output
- **Chat shape:** 30-token prompt, 500-token output

Ten cells. Produce one table.

*Expected finding, and the reason for two shapes:* the ranking is not identical between them.
Quantization's advantage is much larger on the chat shape, because that shape is decode-dominated
and quantization is a bandwidth fix. On the summarization shape the variants cluster more closely.
Ask students to state which variant wins each shape and explain the difference using module 4,
lesson 4.1. **A student who reports one ranking has missed the point of the exercise.**

**2 — Saturation curve.** Take the best variant. Sweep concurrency at 1, 5, 10, 25, 50 against the
vLLM server. Plot throughput and p99 latency together. Mark the knee. Record the concurrency it
sits at.

**3 — Diagnose your own machine.** Using the lesson 5.3 table and your own measurements: which
resource limits your deployment? Cite the specific numbers that support the diagnosis — measured
tokens/sec against calculated ceiling, queue depth, utilization. Name the one change you would
make next and predict its effect in a sentence.

**4 — Write it up.** Produce a benchmark report with the full header from lesson 5.1: model,
hardware, workload, method, and the results table with percentiles and spread. Write it for
someone who was not present and is inclined to doubt you.

This report is a capstone deliverable and the reference point for every remote deployment in
modules 6–8. Say so.

### Summary

- One harness, two workload shapes, every variant — measured identically
- The ranking changed between shapes, and you can explain why
- You have a saturation curve with a marked knee for your own hardware
- You have a written diagnosis of your own bottleneck, supported by numbers
- Everything deployed in Part Two gets measured with this same harness, so the comparisons hold

**Hook to module 6:** Part One is done: you know how inference works, you have made it
substantially faster, and you can prove all of it. It runs on your laptop and nowhere else.
Part Two fixes that, starting with the container.

---

## Notes for Phase 3 (Content Writing)

- **Word budget.** 5.1–5.3 at 1,200–1,600 words; 5.4 at 1,800–2,000. Module total ~6,000 words.
- **Reuse the module 3 fixture** — the 50-request varied-output-length workload — so numbers stay
  comparable across modules.
- **All example tables must be measured**, not invented, on a documented reference machine. State
  the machine. Students compare against these numbers and will notice fabrications.
- **The harness is the module's key asset.** It is extended in module 7 and pointed at remote
  endpoints in module 8, so its interface must be designed for that now. Write it once, correctly.
- **Charts:** the saturation curve with dual y-axes is the module's essential visual. Also useful:
  a small multiples grid of the five variants under two shapes, making the ranking change visible
  at a glance.
- **Define on first use:** warmup, variance, closed-loop and open-loop load generation, saturation
  curve, knee, queue depth, bottleneck, and each of the four bottleneck types.
- **Callouts:** *Common mistake* (best-of-N; benchmarking at concurrency 1; comparing across
  unstated conditions; tuning before diagnosing), *Coming up* (module 7 runs this harness against
  paid endpoints; module 8 against production), *Note* (recognizing a healthy system and stopping).

## Notes for Phase 4 (Assessment)

- Given a flawed benchmark claim, identify what is missing and what it likely hides
- Given a concurrency/throughput/latency table, identify the knee and choose an operating point
  for a stated requirement
- Given metrics — TPOT, TTFT, queue depth, utilization, cache utilization — diagnose the
  bottleneck and prescribe the matching lever
- Include one scenario where the system is healthy and the correct answer is to stop optimizing
- Include one scenario where the client is the bottleneck and the server looks fine
- Given two workload shapes and a variant table, explain why the ranking differs

## Open items

- **The reference machine must be chosen and documented before writing**, since every example
  number in this module comes from it. Recommend a mid-range laptop rather than a workstation, so
  students' numbers land in a comparable range.
- **Exercise 1 runtime.** Ten cells, two of them with 2,000-token prompts on CPU, may exceed the
  lab slot. Phase 3 should time it and, if needed, reduce to three variants for the summarization
  shape while keeping all five for chat — the chat shape is where the interesting finding lives.
