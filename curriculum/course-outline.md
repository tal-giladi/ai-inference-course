# LLM Inference and Deployment

**Course outline — Phase 1 (Curriculum Design)**

## About This Course

Getting a language model to answer a question on your laptop is easy. Getting it to answer
thousands of questions per minute, fast enough that users don't leave, cheaply enough that
finance doesn't complain, and reliably enough that it doesn't wake you at 3am — that is a
different job. This course is about that job.

Over eight modules you take one small open-weights model and carry it the whole distance: run
it, take it apart to see where the time goes, export it to a portable runtime, shrink it,
serve it, measure it under load, put it in a container, and finally deploy it to a rented GPU
and to a production cloud. Every module ends with your hands on a keyboard, and every module
uses the same model, so by the end you have not read about a pipeline — you have built one.

---

## Who This Course Is For

**Target audience:** AI engineers and software developers who already use LLMs and now need to
run them themselves.

**You should already:**

- Have called an LLM through an API and understand roughly what tokens, context windows, and
  prompts are
- Be able to read and write Python (you will not be asked to write much of it)
- Be able to write a Dockerfile, build it, and run the container

**You do NOT need:**

- A GPU for the first five modules — a normal laptop is enough
- Any CUDA experience
- Any model *training* background. This course is entirely about inference: taking a model that
  already exists and running it well
- Prior exposure to ONNX, vLLM, or quantization. Each is introduced from zero

**Time commitment:** ~6.5 hours of instruction and labs, in eight sittings of 45–60 minutes.

---

## What You Will Be Able to Do

By the end of this course you can:

1. **Measure** an inference workload properly — report time-to-first-token, time-per-output-token,
   throughput, and latency percentiles, and explain what each one tells you.
2. **Predict** whether a given model fits on given hardware, using KV cache and weight memory
   arithmetic, before you rent anything.
3. **Export and run** a model on ONNX Runtime, and tune a session for the hardware you have.
4. **Quantize** a model to INT8 or INT4 and defend the accuracy you traded away with evidence.
5. **Serve** a model behind an OpenAI-compatible HTTP API using vLLM, with continuous batching
   configured for your traffic pattern.
6. **Deploy** that server to four targets — a local Docker container, a free Colab GPU, Hugging Face
   Inference Endpoints, and a managed cloud service (SageMaker, Vertex AI, or Azure ML), with RunPod
   as an optional fifth.
7. **Choose** an engine and a deployment target for a new project, and justify the choice with
   numbers for latency, throughput, and cost per million tokens.

Notice that none of these say "understand" or "know." Every one is something you either can do
at a keyboard or cannot. That is deliberate, and the assessments test it that way.

---

## The Model We Carry Through the Course

Rather than meeting a new model every module, you work with **one** model the entire way:

> **Qwen2.5-1.5B-Instruct** — small enough to run on a laptop CPU, large enough that the
> problems are real.

Here is what happens to it:

| Module | What the model becomes |
|--------|------------------------|
| 1 | Raw PyTorch baseline. You measure it and find out how slow it is. |
| 2 | Exported to an ONNX graph, running on ONNX Runtime. |
| 3 | Served by vLLM behind an HTTP API, handling concurrent requests. |
| 4 | Quantized to INT8 and INT4 in GGUF, for CPU. Roughly a quarter the size. |
| 5 | Benchmarked under real load. You now have a numbers table for every variant above. |
| 6 | Re-quantized to AWQ for GPU serving, then packaged into a Docker image that starts, reports healthy, and serves. |
| 7 | Running on someone else's GPU — a Hugging Face Inference Endpoint. |
| 8 | Running on AWS, GCP, or Azure, with monitoring and a cost model. |

Keep a running results file from module 1 onward. By module 5 it becomes the evidence you argue
from, and in the capstone it becomes the thing you hand in.

---

## Lab Environment and Cost

Four environments. Full setup, and the cost-control steps for each, are in
`assets/lab-environments.md`.

| Environment | Used in | Hardware | Cost | Docker? |
|---|---|---|---|---|
| **Your laptop** | 1–2, 4–5 | CPU | Free | Yes |
| **Local Docker** | 3, 6 | CPU | Free | — |
| **Google Colab** | 3, 6, 8 fallback | T4 GPU | Free | **No** |
| **Hugging Face Inference Endpoints** | 6–8 | GPU | ~$0.50–1.00/hr | Yes |

**Modules 1–5 — your laptop, no spend.** Python 3.10+, roughly 15 GB of free disk. Windows, macOS
(Intel or Apple Silicon), or Linux. Everything runs on CPU. It will be slow — that is not a bug in
the course, it is the subject of the course.

**Module 3 and module 6 split their labs**, and the split is structural rather than convenience:

> **Colab cannot run Docker** — no daemon, no privileged access. And **container engineering is
> entirely testable on CPU**: layer ordering, image size, weight strategy, health and readiness need
> no GPU at all.
>
> So container work runs locally on CPU, and GPU behaviour is measured on Colab. Each lab is
> explicitly two tracks, and the required track never needs a GPU.

This also removes the course's biggest fragility. vLLM's CPU build is awkward to install directly
and fails differently on each platform; running it from the official container gives every student
the same known-good environment with one command — and previews module 6 before they get there.

**Modules 6–8 — a Hugging Face Inference Endpoint.** Students already have an account; they add a
payment method. **Budget $3–8 total**, which assumes pausing endpoints between sessions and deleting
them at the end. Every module from 6 opens with expected spend and closes with the teardown step.

**Before module 1**, students complete `assets/setup-guide.md`: Python, virtual environment, Docker
Desktop, and the model weights (~3 GB). It ships with module 1's materials so nobody watches a
progress bar during class time.

---

## Module Map

| # | Module | Time | Hardware |
|---|--------|------|----------|
| 1 | Inference Fundamentals and Metrics | 45 min | CPU |
| 2 | ONNX Runtime | 45 min | CPU |
| 3 | vLLM and Continuous Batching | 50 min | Local Docker (CPU) + Colab (GPU) |
| 4 | Quantization | 50 min | CPU |
| 5 | Benchmarking and Performance Tuning | 45 min | CPU |
| 6 | Containerized Local Serving | 45 min | Local Docker (CPU) + Colab (GPU) |
| 7 | Hosted and Rented GPU Deployment | 50 min | Hugging Face |
| 8 | Cloud Deployment and Capstone | 60 min | Hugging Face / Colab |
| | **Total** | **6h 30m** | |

The first five modules build the engine knowledge. The last three take what you built and put it
somewhere other people can reach it. Cost and operational risk both increase as you move right,
which is intentional — you learn the cheap, safe things first.

---

# Part One — How Inference Works

## Module 1 — Inference Fundamentals and Metrics

**Duration:** 45 minutes | **Hardware:** CPU | **Prerequisites:** none

**Purpose:** Establish the vocabulary and the measurements that every remaining module depends
on, by watching a real model generate text slowly and finding out exactly where the time goes.

**Learning objectives.** After this module you can:

1. Explain the difference between the prefill and decode phases of generation, and identify which
   one dominates for a given request shape.
2. Calculate the memory a model needs — weights plus KV cache — for a given batch size and
   sequence length, and predict whether it fits in a given amount of RAM or VRAM.
3. Measure and report time-to-first-token, time-per-output-token, and tokens-per-second for a
   running model.

**Key topics:**

- Prefill vs decode: why the first token is expensive and every token after it is cheap-ish
- The KV cache — what it stores, why it exists, and why it grows with every token
- Memory arithmetic: weight bytes = parameters × bytes-per-parameter; KV cache bytes as a
  function of layers, heads, sequence length, and batch size
- The four numbers that matter: TTFT, TPOT, throughput, and latency percentiles — and why an
  average latency figure alone is close to useless
- Compute-bound vs memory-bandwidth-bound, and why decode is almost always the latter

**Lab — "Where Does the Time Go?":** Run Qwen2.5-1.5B on your CPU. Time the first token and the
tokens after it separately. Vary the prompt length and watch prefill grow; vary the output
length and watch decode grow. Compute the KV cache size by hand, then confirm it against
observed memory. Start your results file with the baseline numbers.

---

## Module 2 — ONNX Runtime

**Duration:** 45 minutes | **Hardware:** CPU | **Prerequisites:** Module 1

**Purpose:** Learn to separate a model from the framework that trained it, so it can run
efficiently on hardware that framework was never tuned for.

**Learning objectives.** After this module you can:

1. Export a Hugging Face transformer model to the ONNX format and validate that the exported
   graph produces the same outputs as the original.
2. Select and configure an ONNX Runtime execution provider appropriate to your hardware.
3. Tune an inference session — threading, graph optimization level, and I/O binding — and measure
   the effect of each change.
4. Decide when ONNX Runtime is the right choice for a workload and when it is not.

**Key topics:**

- What ONNX actually is: a portable description of a computation graph, not a runtime
- Execution providers — the pluggable backends (CPU, CUDA, TensorRT, DirectML, CoreML) that ONNX
  Runtime dispatches operations to
- Exporting with Optimum, and the two things that usually break: dynamic shapes and unsupported
  operators
- Graph optimizations: operator fusion, constant folding, and what "level 3" is doing for you
- Session tuning knobs — intra- and inter-op thread counts, and why more threads is not
  monotonically better
- Where ONNX Runtime wins (CPU serving, edge, embedded, non-NVIDIA hardware, small models) and
  where it loses (large-batch GPU LLM serving — which is module 3's job)

**Lab — "Export and Tune":** Export Qwen2.5-1.5B to ONNX. Verify output parity against the
PyTorch baseline. Then run the same benchmark from module 1 and add the ONNX number to your
results file. Sweep the thread count and graph optimization level, and find the fastest
configuration for *your* laptop.

---

## Module 3 — vLLM and Continuous Batching

**Duration:** 50 minutes | **Hardware:** CPU (walkthrough) + guided GPU demo
**Prerequisites:** Modules 1–2

**Purpose:** Understand why a purpose-built LLM server outperforms a naive loop by an order of
magnitude at scale, and stand one up behind a real API.

**Learning objectives.** After this module you can:

1. Explain how PagedAttention manages KV cache memory, and why it eliminates the waste that
   fixed-size cache allocation creates.
2. Describe continuous batching and calculate the throughput difference it makes versus static
   batching for a workload with varied output lengths.
3. Launch a vLLM server exposing an OpenAI-compatible API and drive it with concurrent clients.
4. Configure the scheduler and memory settings for a target latency or a target throughput — and
   articulate why you cannot have both.

**Key topics:**

- The problem: static batching wastes GPU time whenever requests in a batch finish at different
  times, which is always
- Continuous batching — new requests join the running batch the moment a slot frees, instead of
  waiting for the whole batch to drain
- PagedAttention — KV cache stored in fixed-size blocks like operating-system virtual memory
  pages, so memory is allocated as needed rather than reserved for the worst case
- The OpenAI-compatible server surface, and why compatibility with an existing API shape matters
  more than it sounds
- Key settings: GPU memory utilization, max concurrent sequences, max model length — and the
  trade each one makes
- The throughput/latency tension: batching harder raises tokens-per-second and raises
  per-request latency at the same time

**Lab — "Serve It":** Launch vLLM serving Qwen2.5-1.5B. Send one request, then ten concurrent,
then fifty, and watch per-request latency and aggregate throughput move in opposite directions.
Chart both. A guided GPU demo (recorded, or run on a free Colab session) shows the same
experiment at scale where the effect is dramatic.

---

## Module 4 — Quantization

**Duration:** 50 minutes | **Hardware:** CPU | **Prerequisites:** Modules 1–3

**Purpose:** Make the model substantially smaller and faster, and learn to prove how much quality
that cost — instead of guessing.

**Learning objectives.** After this module you can:

1. Distinguish the common numeric formats (FP16, BF16, FP8, INT8, INT4) by memory footprint and
   by where hardware support actually exists.
2. Apply post-training quantization to a model using GPTQ, AWQ, or GGUF, and explain what
   calibration data does and why a bad calibration set produces a bad model.
3. Measure the quality cost of quantization with a repeatable evaluation, and decide whether the
   trade is acceptable for a stated use case.

**Key topics:**

- Why quantization speeds up decode: decode is memory-bandwidth-bound, so smaller weights move
  faster, independent of any arithmetic speedup
- The format landscape: what each of FP16, BF16, FP8, INT8, INT4 costs in bytes, and which
  hardware runs it natively
- Post-training quantization vs quantization-aware training, and why this course only needs the
  former
- Calibration — running sample data through the model to learn the value ranges each layer sees
- The method zoo, plainly: GPTQ (layer-wise, GPU, accurate), AWQ (protects the weights that
  matter most), GGUF (the llama.cpp family, excellent on CPU)
- Measuring damage honestly: perplexity as a smoke test, task evaluation as the real answer

**Lab — "Shrink It and Prove It":** Quantize Qwen2.5-1.5B to INT8 and INT4. Record size, load
time, and tokens-per-second for each against the FP16 baseline. Then run the same 30-prompt
evaluation set through all three and score them. Write two sentences recommending one variant
for a customer-facing chatbot, and defend it with your own numbers.

---

## Module 5 — Benchmarking and Performance Tuning

**Duration:** 45 minutes | **Hardware:** CPU | **Prerequisites:** Modules 1–4

**Purpose:** Turn ad-hoc timing into a benchmark you would be willing to show a skeptical
colleague, and learn to read one to find the bottleneck.

**Learning objectives.** After this module you can:

1. Design a benchmark with a realistic workload shape, a warmup phase, and enough runs to report
   percentiles rather than a single lucky number.
2. Generate load at controlled concurrency and produce a saturation curve for a serving setup.
3. Diagnose which resource — compute, memory bandwidth, memory capacity, or the network — is
   limiting a given deployment, and name the specific change that would move it.

**Key topics:**

- What makes a benchmark trustworthy: warmup, repetition, fixed seeds, a stated workload, and
  reported percentiles (p50/p90/p99) instead of a mean
- Workload shape matters — a summarization workload (long prompt, short output) and a chat
  workload (short prompt, long output) stress completely different things
- Load generation and the saturation curve: raise concurrency until throughput stops rising and
  latency starts climbing; that knee is your capacity
- Reading the bottleneck: a symptom-to-cause table for the four usual suspects
- The tuning levers you now have, ranked by effect: quantization, batching configuration, engine
  choice, session and thread tuning
- Reporting results so someone else can reproduce them

**Lab — "The Comparison Table":** Build a reusable benchmark script and run it across every
variant you have made — PyTorch, ONNX Runtime, vLLM, INT8, INT4 — under two workload shapes.
Produce one table and one saturation chart. This artifact is the direct input to your capstone,
so make it good.

---

# Part Two — Getting It Deployed

## Module 6 — Containerized Local Serving

**Duration:** 45 minutes | **Hardware:** Rented GPU (or free Colab) | **Prerequisites:** Modules 3, 5

**Purpose:** Package the server into an image that starts reliably, reports its own health, and
behaves the same on your machine and on a rented one.

**Learning objectives.** After this module you can:

1. Write a Dockerfile for a GPU inference server that keeps the image small and does not
   re-download model weights on every start.
2. Run that container with GPU access and confirm the GPU is actually visible inside it.
3. Implement health and readiness endpoints that correctly distinguish "process is alive" from
   "model is loaded and ready to serve."
4. Provision and safely shut down a rented GPU instance.

**Key topics:**

- Base image choice — CUDA runtime vs devel, and the size difference it makes
- Layer ordering and build caching, so a code change does not trigger a 10 GB rebuild
- Weights are not code: bake them into the image, mount them as a volume, or fetch at startup —
  and the trade-off each makes between image size and cold-start time
- GPU passthrough: the container toolkit, the GPU flag, and how to verify from inside the
  container rather than hoping
- Health vs readiness — an LLM container is alive long before it can answer, and getting this
  wrong makes an orchestrator route traffic into a still-loading model
- Configuration surface: environment variables, and secrets that must never be baked into a layer
- Renting a GPU: provisioning, connecting, and — the part people forget — destroying it

**Lab — "Ship the Container":** Write the Dockerfile for your vLLM server. Build it, run it
locally with GPU passthrough on a rented instance, confirm the GPU is visible from inside, and
hit both the health endpoint and the completion endpoint. Then measure cold-start time under
each of the three weight-loading strategies and pick one.

---

## Module 7 — Hosted and Rented GPU Deployment

**Duration:** 50 minutes | **Hardware:** Rented GPU | **Prerequisites:** Module 6

**Purpose:** Put the model on infrastructure you do not own — on both a managed platform and a
raw rented GPU — and learn what each one is actually charging you for.

**Learning objectives.** After this module you can:

1. Deploy a model to Hugging Face Inference Endpoints and configure autoscaling, including
   scale-to-zero.
2. Deploy the same model to RunPod as both a persistent pod and a serverless worker, and explain
   which fits which traffic pattern.
3. Calculate cost per million tokens for a deployment from its hourly rate and measured
   throughput, and compare that against a commercial API's list price.
4. Diagnose and reduce cold-start latency on a scale-to-zero deployment.

**Key topics:**

- Managed endpoints vs raw rented GPUs: what you give up (control, portability) and what you buy
  back (time, ops burden)
- Hugging Face Inference Endpoints — deploying from a repo, instance sizing, autoscaling,
  scale-to-zero, and private endpoints
- RunPod pods (persistent, you manage it, cheap per hour) vs serverless (scales to zero, pays per
  second, cold starts)
- The cold start, decomposed: container pull, then weight load, then engine warmup — each
  attacked differently
- The cost arithmetic that actually matters: dollars-per-hour ÷ (tokens-per-second × 3600) ×
  1,000,000 = dollars per million tokens — and how badly low utilization wrecks it
- Build-vs-buy: at what request volume does self-hosting beat a commercial API, honestly
  accounting for your own time

**Lab — "Two Landlords":** Deploy Qwen2.5-1.5B to a Hugging Face Inference Endpoint and to RunPod
serverless. Benchmark both with the module 5 script. Measure cold start on each. Build a
cost-per-million-tokens table covering both, plus your module 6 self-managed container, plus a
commercial API for reference. Write down which you would choose for 100 requests/day and which
for 100 requests/second — they should not be the same answer.

---

## Module 8 — Cloud Deployment and Capstone

**Duration:** 60 minutes | **Hardware:** Rented GPU | **Prerequisites:** Modules 6–7

**Purpose:** Deploy to a hyperscaler the way a production team would, add the observability that
makes it operable, and take on the capstone.

**Learning objectives.** After this module you can:

1. Deploy a containerized inference server to a managed cloud service — AWS SageMaker, GCP Vertex
   AI, or Azure ML — including the container registry and IAM setup it requires.
2. Instrument a deployment with the metrics and logs needed to operate it: latency percentiles,
   throughput, error rate, GPU utilization, and queue depth.
3. Compare the three hyperscalers' inference offerings on the axes that decide real projects: GPU
   availability, cold start, cost model, and lock-in.

**Key topics:**

- The shared pattern beneath all three clouds: push image to a registry → register a model →
  create an endpoint → attach autoscaling → wire up monitoring. The vocabulary differs; the shape
  does not
- SageMaker, Vertex AI, and Azure ML — the specific path through each, and where each is
  genuinely stronger
- IAM done minimally: the smallest permission set that lets the endpoint pull its image and read
  its weights
- Observability for inference specifically — the four golden signals plus GPU utilization and
  queue depth, and what each looks like when things go wrong
- GPU quota and availability, the constraint that surprises teams late
- Production concerns in brief: rolling updates, endpoint versioning, and having a rollback

**Lab — "Production Deployment":** Deploy your container to one hyperscaler of your choice.
Configure autoscaling and a monitoring dashboard. Run the module 5 benchmark against the
production endpoint and compare it to every earlier number in your results file.

---

## Capstone Project

Assigned in module 8; expanded into a full brief with a rubric in Phase 4.

**The task.** Take Qwen2.5-1.5B-Instruct from raw weights to a deployed, monitored, documented
endpoint — and justify every choice you made along the way with your own measurements.

**What you hand in:**

1. **A working endpoint** — deployed to a target you choose, reachable, with monitoring attached.
2. **A results table** — the benchmark numbers for every variant you built across modules 1–5 and
   every target you deployed to in 6–8, under a stated workload shape, reported as percentiles.
3. **A cost model** — dollars per million tokens for your chosen deployment at three utilization
   levels, compared against a commercial API.
4. **A one-page decision memo** — which engine, which quantization, which deployment target, and
   why. Every claim in it must point at a number in your results table.

**A scenario is provided** (expected traffic, latency requirement, budget ceiling) so the "right"
answer is constrained rather than open-ended. Two students choosing differently can both score
full marks — if both defended the choice with evidence. A correct choice with no evidence does
not.

---

## Objective Coverage Map

Every course outcome maps to the modules that build it, and every module serves at least one
outcome. Phase 5's review checks this table against the finished lessons.

| # | Course outcome | Built in | Assessed in |
|---|----------------|----------|-------------|
| 1 | Measure inference properly (TTFT, TPOT, throughput, percentiles) | 1, 5 | 1, 5, capstone |
| 2 | Predict memory fit from model and workload | 1 | 1, 3, capstone |
| 3 | Export and run on ONNX Runtime | 2 | 2 |
| 4 | Quantize and defend the accuracy trade | 4 | 4, capstone |
| 5 | Serve via vLLM with continuous batching | 3, 6 | 3, 6 |
| 6 | Deploy to Docker, Hugging Face, RunPod, and a hyperscaler | 6, 7, 8 | 6, 7, 8, capstone |
| 7 | Choose an engine and target, justified by numbers | 2, 4, 5, 7, 8 | capstone |

| Module | Serves outcomes |
|--------|-----------------|
| 1 | 1, 2 |
| 2 | 3, 7 |
| 3 | 5, 2 |
| 4 | 4, 7 |
| 5 | 1, 7 |
| 6 | 5, 6 |
| 7 | 6, 7 |
| 8 | 6, 7 |

---

## Design Notes for Later Phases

*Not student-facing. Guidance for Phases 2–5.*

- **Sequencing rationale.** Module 1 supplies the vocabulary and metrics every later module
  measures against. ONNX precedes vLLM because it runs on CPU and teaches the graph/runtime split
  cleanly. Quantization follows both engines so students have two things to quantize.
  Benchmarking closes Part One so it can compare every artifact built before it. Part Two moves
  outward in blast radius — local container, then someone else's GPU, then production cloud —
  which also tracks increasing cost and increasing ops burden.
- **The results file is the spine.** Started in module 1, added to in every module, submitted as
  part of the capstone. Phase 3 lessons should each end by prompting the student to add a row.
- **Jargon rule.** PagedAttention, execution provider, calibration, prefill, saturation curve,
  readiness probe — each gets a plain-language definition at first use, per CLAUDE.md Rule 2.
- **Difficulty ramp.** Modules 1–2 are guided, with full commands supplied. Modules 3–5 give the
  goal and partial scaffolding. Modules 6–8 give requirements and let the student build.
- **Cost discipline.** Every module from 6 onward opens by stating expected spend and closes by
  reminding the student to destroy the instance.
- **Volatility warning.** vLLM flags, RunPod's console, and the hyperscaler UIs change fast. Phase
  3 should write these labs against documented concepts with a version noted, and avoid narrating
  click-by-click UI paths that will rot.
