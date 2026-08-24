# LLM Inference and Deployment

**Course summary**

---

## What this course is

An eight-module, six-and-a-half-hour practical course that takes one small open-weights language
model and carries it the whole distance: run it, take it apart to find where the time goes, export
it to a portable runtime, shrink it, serve it, measure it under load, containerize it, and deploy it
to a managed GPU endpoint and a production cloud.

Every module ends with hands on a keyboard. Every module uses the same model. By the end, students
have not read about a deployment pipeline — they have built one, measured every stage of it, and
written a defence of the choices they made.

**Audience:** AI engineers and software developers who already use LLMs and now need to run them
themselves.

**Prerequisites:** you have called an LLM through an API, can read Python, and can write a
Dockerfile. No CUDA experience, no training background, and — for the first five modules — no GPU.

**Cost to the student:** $3–8 total. Modules 1–5 are free. GPU work runs on free Google Colab and on a Hugging Face Inference Endpoint — no GPU of their own is needed at any point.

---

## What students can do at the end

1. **Measure** an inference workload properly — TTFT, TPOT, throughput, and latency percentiles —
   and explain what each one indicates
2. **Predict** whether a model fits given hardware, from KV cache and weight arithmetic, before
   renting anything
3. **Export and run** a model on ONNX Runtime, tuned for the hardware in front of them
4. **Quantize** a model and defend the accuracy traded away with evidence
5. **Serve** a model behind an OpenAI-compatible API using vLLM with continuous batching
6. **Deploy** to four targets: a local Docker container, a free Colab GPU, Hugging Face Inference
   Endpoints, and a managed cloud service
7. **Choose** an engine and a deployment target for a new project, justified with numbers for
   latency, throughput, and cost per million tokens

None of these say "understand" or "know." Each is something a student can either do at a keyboard
or cannot, and the assessments test them that way.

---

## Structure

### Part One — How Inference Works *(local, free)*

| # | Module | Time | The core idea |
|---|---|---|---|
| 1 | Inference Fundamentals and Metrics | 45 min | Generation is two phases, and decode is memory-bandwidth-bound |
| 2 | ONNX Runtime | 45 min | A model is a graph; the thing that executes it is a separate choice |
| 3 | vLLM and Continuous Batching | 50 min | Static batching wastes two-thirds of a GPU; here is why and what fixes it |
| 4 | Quantization | 50 min | Smaller weights are faster — and you must prove what that cost |
| 5 | Benchmarking and Performance Tuning | 45 min | Measure so a skeptic can reproduce it; diagnose before you optimize |

### Part Two — Getting It Deployed *(Colab + Hugging Face)*

| # | Module | Time | The core idea |
|---|---|---|---|
| 6 | Containerized Local Serving | 45 min | Liveness and readiness are minutes apart for an inference server |
| 7 | Hosted and Rented GPU Deployment | 50 min | Utilization dominates cost far more than the hourly rate does |
| 8 | Cloud Deployment and Capstone | 60 min | Three clouds, one five-step pattern; then defend your choices |

**Total: 6 hours 30 minutes**, in eight sittings.

---

## The running example

One model — **Qwen2.5-1.5B-Instruct** — carried through every module:

| Module | What it becomes |
|---|---|
| 1 | Raw PyTorch baseline. Students measure it and find out how slow it is |
| 2 | Exported to an ONNX graph, tuned for their own processor |
| 3 | Served by vLLM behind an HTTP API, handling concurrent requests |
| 4 | Quantized to INT8 and INT4 in GGUF, for CPU |
| 5 | Benchmarked under load, across two workload shapes |
| 6 | Re-quantized to AWQ for GPU serving, then containerized |
| 7 | Running on a Hugging Face Inference Endpoint, with a cost model |
| 8 | Running on a hyperscaler, monitored, with a cost model |

**Students keep one `results.md` from module 1 onward.** Every module adds rows. By module 8 it
holds every variant and every deployment target, measured identically — and it becomes the evidence
their capstone argues from.

That file is the course's structural spine. It converts eight separate labs into one continuous
investigation.

---

## Assessment

**Eight module quizzes**, 6–8 questions each, weighted toward application: calculate whether this
fits, diagnose this bottleneck, decide whether to ship this, explain why this result is impossible.

Three design choices worth naming:

- **Two questions have deliberately impossible results.** Students must recognize that a
  suspiciously good number is evidence of a bad measurement, not a good system
- **"Nothing is wrong" is sometimes the correct answer.** Recognizing a healthy system and stopping
  is a genuine skill
- **Paired scenarios** force two different answers from one dataset, teaching that "best" is a
  property of the use case

**A capstone project.** Take the model from raw weights to a deployed, monitored endpoint for a
constrained scenario, and submit four things: a working endpoint with a dashboard, a results table,
a cost model, and a one-page decision memo.

> The capstone does not test whether students picked the option the instructor had in mind. It
> tests whether their reasoning is supported by measurements they took. **Two students who choose
> differently can both score full marks.** A student who chooses what an expert would choose, with
> no evidence, does not.

---

## Materials

| Directory | Contents |
|---|---|
| `brief/` | Course brief |
| `curriculum/` | Course outline plus 8 module plans, each with lesson-by-lesson design notes, Phase 3/4 guidance, and open items |
| `lessons/` | 33 lessons across 8 modules, 45,000 words |
| `assessments/` | 8 module quizzes with full answer keys, plus the capstone brief and rubric |
| `assets/` | Setup guide, lab-environments guide, 30-prompt evaluation set, scoring script, 50-request workload fixture |
| `output/` | This summary, review notes, instructor guide |

Every lesson follows Concept → Example → Practice → Summary, runs 1,000–2,000 words, and ends with a
hook into the next.

---

## Design principles

**Measure before you optimize.** Installed in module 1, enforced in module 5, and assessed
throughout. The course repeatedly shows students diagnosing a bottleneck and choosing the matching
lever, and shows what happens when they do not.

**Honest ranges, never headline numbers.** The course never promises a speedup multiple. Module 2
says 1.3–2× and explains the variance. Module 4 says 2.5–3.5× and explains the three reasons it is
not 4×. A student who under-performs a promised figure concludes they failed; a student who lands
inside a stated range concludes the theory held.

**Every abstract concept gets arithmetic.** The KV cache is not "memory that grows" — it is 28 KB
per token, which is 3.6 GB at batch 32, which is more than the weights. PagedAttention is not
"efficient memory management" — it is 713 concurrent conversations instead of 71.

**Cost discipline is structural, not advisory.** Every module from 6 onward opens with expected
spend and closes with a teardown step. Students learn all three stop mechanisms — scale-to-zero,
pause, delete — and why pausing is the habit: it does not depend on their scaling configuration
being correct.

**Portability was a design goal.** The container built in module 6 runs a standard engine behind a
standard API, so the same image deploys to Hugging Face, RunPod, and any hyperscaler. Module 8 names
this as a deliberate low-lock-in choice rather than letting it pass unnoticed.

---

## What this course deliberately excludes

Named explicitly in the closing lesson, with the connection back to what students now know:

- **Training and fine-tuning** — this course is entirely about running models that already exist
- **Multi-GPU and tensor parallelism** — module 1's memory arithmetic is what tells you when you
  have reached this point
- **Speculative decoding** — attacks decode's sequential bottleneck directly
- **Structured output and constrained generation**
- **Multi-model routing** — largely an economics problem built on module 7's cost arithmetic

---

## Status

**Content complete.** All eight modules planned, written, and assessed. Internal consistency
verified: numeric figures agree across all 52 files, every learning outcome is built and assessed,
all durations and word counts sit inside their stated ranges.

**Two items require a technical run-through before first delivery**, detailed in
`output/review-notes.md`: replacing illustrative example numbers with measurements from a designated
reference machine, and supplying a working runtime adapter for the evaluation script.

Two further items were resolved during review: the vLLM CPU fragility (now runs from the official
container) and the module 6 Colab question (lab split into a local-Docker track and a Colab track).
