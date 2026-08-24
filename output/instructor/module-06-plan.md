# Module 6 — Containerized Local Serving

**Module plan — Phase 2 (Module Architecture)**

**Duration:** 45 minutes | **Hardware:** Local Docker (CPU) + Colab (GPU) | **Prerequisites:** Modules 3, 5

---

## Module Purpose

Part One produced a fast model on one laptop. Part Two makes it reachable, and the container is
the unit of everything that follows: modules 7 and 8 both take the image built here and hand it to
someone else's infrastructure.

Students already know Docker — the brief assumes it. What they do not know is what makes an
*inference* container different from the web-service containers they have built: multi-gigabyte
weights that must not live in a layer they rebuild, GPU access that has to be verified rather than
assumed, and a startup that takes minutes during which the process is running but useless. That
last one is the module's most transferable idea.

This is also the first module that costs money, so it carries the course's cost discipline: state
the spend up front, destroy the instance at the end.

## Module Learning Objectives

- **LO1** — Write a Dockerfile for a GPU inference server that keeps the image small and does not
  re-download model weights on every start.
- **LO2** — Run that container with GPU access and confirm the GPU is actually visible inside it.
- **LO3** — Implement health and readiness endpoints that correctly distinguish "process is alive"
  from "model is loaded and ready to serve."
- **LO4** — Obtain a GPU (free Colab or a Hugging Face endpoint), verify it is actually being used,
  and release it so it stops consuming resources.

## Lesson Sequence

| # | Lesson | Time | Serves | Depends on |
|---|--------|------|--------|-----------|
| 6.1 | The Inference Dockerfile | 12 min | LO1 | Module 3 |
| 6.2 | Weights Are Not Code | 10 min | LO1 | 6.1 |
| 6.3 | Getting a GPU, and Proving You Have One | 11 min | LO2, LO4 | 6.1 |
| 6.4 | Lab — Ship the Container | 12 min | LO3, and all | all |
| | **Total** | **45 min** | | |

**Lab structure.** Lesson 6.4 splits into **Track A (local Docker, CPU)** for all container
engineering — layer ordering, weight strategy, health and readiness, cold-start composition, none of
which needs a GPU — and **Track B (Colab)** for GPU behaviour and the AWQ conversion. Colab cannot
run Docker, which is why the split exists rather than being a convenience.

**Cost note for every lesson from 6.3 onward:** open by stating expected spend, close by reminding
the student to release the resource — disconnect the Colab runtime, pause the endpoint. Phase 3
should treat this as a template, not a suggestion.

---

## Lesson 6.1 — The Inference Dockerfile

**Time:** 12 minutes | **Objective:** LO1

### Concept

Frame it as a diff against what students already know. A typical web-service container is tens or
hundreds of megabytes, starts in a second, and needs no special hardware. An inference container
is several gigabytes before the model, takes minutes to become useful, and needs a GPU. Three
consequences.

**Base image choice.** CUDA images come in variants, and the size difference is large:

- **`devel`** — includes the full toolkit and compilers. Multiple gigabytes. Needed only if you
  compile CUDA code at build time
- **`runtime`** — the libraries required to *run* CUDA code. Substantially smaller
- **`base`** — minimal; usually too minimal for a serving stack

The rule: build with `devel` if you must compile, then copy the result into a `runtime` image with
a multi-stage build. For a straightforward vLLM install, `runtime` alone is usually enough. Note
that CUDA version compatibility between the image, the driver on the host, and the serving library
is a real constraint and a common source of confusing failures — the container's CUDA runtime must
be compatible with the host's driver.

**Layer ordering and build caching.** Docker caches layers and invalidates everything after the
first change. So the order is: system packages, then Python dependencies, then application code.
Copying the whole source tree before the dependency install is the classic error, and it turns a
one-line change into a full rebuild of a multi-gigabyte layer. Students know this pattern from web
services; the stakes are simply much higher here.

**Image size matters more than usual**, and for a specific reason worth naming now: in module 7,
every cold start pulls this image. Size becomes latency, and latency becomes money. That is why
the tidiness is not cosmetic.

Practical reductions: `--no-install-recommends`, clean package caches in the same layer that
created them, `pip install --no-cache-dir`, and a `.dockerignore` that excludes the model
directory, the results file, and the virtual environment.

### Example

A complete, annotated Dockerfile for the module 3 vLLM server. Every line commented with what it
does and why it is in that position. Show the build, then `docker image ls` with the final size.

Then the instructive contrast: rebuild after a one-line application change with correct layer
ordering (fast, cached) and with the source copied too early (slow, full rebuild). Report both
times. The number makes the argument better than the explanation does.

### Practice

1. **Fix a broken Dockerfile.** Supply one with three planted problems: `devel` base where
   `runtime` would do, source copied before requirements, and package caches left in the image.
   Students identify all three and state the cost of each.
2. **Predict the invalidation.** Given a Dockerfile and three changes — editing application code,
   adding a dependency, changing a system package — which layers rebuild in each case?
3. **Write a `.dockerignore`** for this project. What must not enter the build context, and why?
   *(Model weights, `results.md`, the virtual environment, `.git` — build context is uploaded to
   the daemon, so a stray 3 GB model directory slows every single build.)*

### Summary

- Inference containers are large, slow to start, and hardware-dependent — different constraints
  from web services
- Use `runtime` CUDA images unless you compile; multi-stage if you must
- Order layers from least to most frequently changed
- Image size becomes cold-start latency, which becomes money in module 7
- Keep the model out of the build context

**Hook to 6.2:** Everything so far treats the image as code plus dependencies. The model weights
are neither, they are three gigabytes, and where you put them is a genuine architectural decision
with no universally right answer.

---

## Lesson 6.2 — Weights Are Not Code

**Time:** 10 minutes | **Objective:** LO1

### Concept

State the problem cleanly: the model is 3 GB (larger for real production models), it changes on a
different schedule from the code, and it has to be somewhere the container can read at startup.
Three options, and a real trade among them.

**Option A — bake weights into the image.**
Image grows by the model size. Startup is fastest: weights are already on local disk when the
container starts. Pull is slow and happens on every cold start on a new machine. Rebuilding for a
model change means rebuilding a very large image. *Best when: the model rarely changes, cold
starts are frequent, and registry bandwidth is good.*

**Option B — mount weights as a volume.**
Image stays small. Weights are managed separately and shared across containers on the same host.
Startup is fast. But the volume must exist on every host you deploy to, which is fine locally and
awkward on managed platforms that may not offer persistent storage. *Best when: developing
locally, or running multiple containers on hosts you control.*

**Option C — download at startup.**
Image is small, model is chosen at runtime by configuration, and updating the model needs no
rebuild. Every cold start pays a multi-gigabyte download. *Best when: the model changes often,
storage is cheap, and cold starts are rare — a long-running server rather than a scale-to-zero
one.*

**The rule to give them:** frequent cold starts favour baking; frequent model changes favour
downloading; local development favours mounting. Then the caching nuance that makes C tolerable in
practice: platforms that cache the download between invocations turn a scale-to-zero deployment's
repeated cost into a one-time one. Module 7 measures exactly this.

**Secrets, briefly but firmly.** Private model repositories need a token. A token in a build
argument or an environment variable baked into a layer is in the image permanently and recoverable
by anyone who pulls it — deleting the file in a later layer does not remove it. Tokens are injected
at runtime. One paragraph, stated as a rule.

### Example

Show all three strategies as concrete Dockerfile and run-command fragments, then a comparison
table filled with measured numbers:

| Strategy | Image size | Cold start | Warm start | Model change requires |
|---|---|---|---|---|
| Baked | large | slow pull, fast load | fast | image rebuild |
| Mounted | small | fast, needs volume | fast | replace files |
| Downloaded | small | slow every cold start | fast | config change only |

**Content Writer: measure these on the reference rented instance and fill in real durations.**
Exercise 4 in lesson 6.4 has students reproduce this table, so the reference numbers must be real.

### Practice

Three deployment scenarios; choose a strategy and justify in one sentence:

1. A production endpoint serving one fixed model, running continuously for months *(baked, or
   downloaded once with caching — cold starts are rare either way; the deciding factor is
   deployment convenience)*
2. A serverless endpoint that scales to zero and receives sporadic traffic *(baked, and keep the
   image as small as possible — every cold start pays the pull)*
3. A research platform where users select from twenty models *(downloaded, with a shared cache —
   baking twenty models is absurd)*

### Summary

- Three strategies: bake, mount, download — each trading image size against cold-start time
- Cold-start frequency and model-change frequency decide it
- Volumes are excellent locally and often unavailable on managed platforms
- Never bake a token into a layer; deleting it later does not remove it
- Platform-level caching is what makes runtime download viable at scale

**Hook to 6.3:** The image is designed. Now it needs a GPU to run on — one you do not own yet —
and it needs to be able to prove it actually got one.

---

## Lesson 6.3 — Renting a GPU, and Proving You Have One

**Time:** 11 minutes | **Objectives:** LO2, LO4

### Concept

**Open with the money.** This lesson spends real currency. State the expected cost for the whole
module (a few dollars), the hourly rate range for a 24 GB-class GPU, and the single rule that
matters: **you are billed while the instance exists, not while you are using it.** A forgotten
instance costs more than the entire course. Repeat this at the end.

**Provisioning**, taught generically rather than as a click path, since consoles change:

- Choose a GPU with enough VRAM. For a 1.5B model, 24 GB is generous; state the arithmetic from
  module 1 rather than a recommendation, so the skill transfers to a 70B model
- Choose a region — closer means lower network latency in your measurements
- Choose an image with the GPU driver and container toolkit preinstalled, which saves real time
- Note the difference between stopping and destroying: stopped instances often still bill for
  attached storage

**GPU passthrough.** A container does not see the host GPU by default. It requires the container
toolkit installed on the host and an explicit flag at run time. Explain the layering, because it
is where confusion lives: the **driver** is on the host; the **CUDA runtime** is in the container;
the **toolkit** connects them. A mismatch between the host driver and the container's CUDA version
fails in ways whose error messages do not say so.

**Verification, given its own beat.** The rule: *verify from inside the container, not from the
host.* The host having a GPU says nothing about the container seeing it. Two checks — the GPU
listing tool inside the container, and the serving framework's own device query. The second
matters because a GPU can be visible to the driver but unusable by the framework due to a version
mismatch.

Name the failure this prevents: a container that silently falls back to CPU. It starts, it
answers, and it is fifty times slower than expected. Students who benchmark it without checking
will produce a plausible-looking number and a completely wrong conclusion. This is a real trap,
and module 5's diagnostic discipline is what catches it.

### Example

Full sequence on the rented instance: provision, connect, verify the host GPU, run the container
with GPU access, verify from inside, and run one inference to confirm. Then show the failure case
— the container running without the GPU flag, the device query reporting no GPU, and the
inference completing anyway at CPU speed. Show the speed difference. That contrast is the lesson.

Close with destruction: shutting down, confirming it is gone from the console, and confirming
billing stopped. Show this every time, not once.

### Practice

1. **Size the instance.** Using module 1's memory arithmetic, what VRAM do you need for
   Qwen2.5-1.5B FP16 with 4,096 context at batch 16? What about a 7B model, same settings? Which
   rentable GPU tiers do each fit? *(The transferable skill is the arithmetic, not the answer.)*
2. **Diagnose.** *Your container starts, answers requests, and produces 3 tokens/sec on an A10G.
   What is wrong and what would you check first?* Answer: it is almost certainly on CPU. Check the
   device query inside the container, then the run flag, then the toolkit on the host.
3. **Cost estimate.** At a stated hourly rate, what do the module 6 and 7 labs cost if you work
   for two hours and destroy the instance? What if you leave it running for a week? *(The second
   number should be uncomfortable, and that is the point.)*

### Summary

- You are billed for existence, not use — destroy instances, do not just stop them
- Driver on the host, CUDA runtime in the container, toolkit connecting them
- GPU access requires an explicit flag; it is never automatic
- Always verify from inside the container, with both the GPU listing and the framework's query
- Silent CPU fallback is the failure mode to fear: it looks like success and is fifty times slower

**Hook to 6.4:** The GPU is confirmed. One thing left before this container is deployable
anywhere: it must be able to tell an orchestrator when it is ready — because for the first several
minutes of its life, it is not.

---

## Lesson 6.4 — Lab: Ship the Container

**Time:** 12 minutes | **Objective:** LO3, integrates all

### Concept

**Health versus readiness** — the module's most transferable idea, and the one thing here that is
genuinely different from ordinary web services.

> **Liveness** answers: is the process alive? If no, restart it.
> **Readiness** answers: can it serve a request right now? If no, do not send it traffic.

For a typical web service these are nearly the same, and people conflate them without cost. For an
inference server they are minutes apart. The container starts, the process runs, the HTTP port
opens — and the model spends the next several minutes loading into VRAM. During that window the
process is perfectly alive and completely unable to answer.

**What goes wrong if you conflate them**, stated concretely because it is the point: the
orchestrator sees a live process, marks it ready, and routes traffic to a model that is still
loading. Requests time out or error. Worse, during a rolling update the orchestrator concludes the
new version is healthy and terminates the old one, causing a full outage at the moment of a
routine deploy.

**Implementation:** liveness returns healthy as soon as the HTTP server is up. Readiness returns
not-ready until the model is loaded and has completed one successful inference, then ready. A
warmup inference in the readiness path is worth the seconds it costs — it catches the silent CPU
fallback from lesson 6.3 and any lazy initialization that would otherwise be paid by the first
real user.

Note that vLLM provides a health endpoint; students should check what it actually reports and add
a readiness endpoint if its semantics do not match what they need. Do not assume the framework's
endpoint means what the orchestrator will assume it means.

### Example

Show both endpoints implemented, the state transition from starting to ready, and the timeline
annotated with what an orchestrator would do at each point under correct and conflated
configurations. A two-track timeline diagram — correct on top, conflated below, with the outage
marked — carries this better than prose. Describe it precisely for Phase 3.

### Practice

**1 — Build and ship.** Write the Dockerfile for your vLLM server using lesson 6.1's structure.
Build it. Record the image size.

**2 — Run with GPU and verify.** Push or transfer the image to the rented instance. Run with GPU
passthrough. Verify from inside the container using both checks from 6.3. Record what each
reported. *Do not proceed until the GPU is confirmed* — every subsequent number depends on it.

**3 — Health and readiness.** Implement both endpoints. Then demonstrate the difference: start the
container and poll both while the model loads. Record the timeline — when liveness first returns
healthy, when readiness first returns ready, and the gap between them. That gap is the number that
makes the concept concrete, and students should write it in their results file.

**4 — Cold start, three ways.** Measure time from `docker run` to readiness under each strategy
from lesson 6.2: baked, mounted, downloaded. Fill in the table:

| Strategy | Image size | Pull time | Load time | Total to ready |
|---|---|---|---|---|

Choose one for your capstone deployment and write one sentence justifying it against your own
numbers.

**5 — Benchmark on GPU.** Run the module 5 harness against the containerized endpoint. This is the
first GPU number in `results.md`, and the comparison against the CPU baseline should be
substantial. Record it, then **destroy the instance and confirm billing stopped.**

### Summary

- Liveness means alive; readiness means able to serve. For inference they are minutes apart
- Conflating them causes timeouts under load and outages during rolling updates
- Put a warmup inference in the readiness check — it also catches silent CPU fallback
- Cold start = pull + load + warmup, and the weight strategy decides how it splits
- You have a working, verified, GPU-accelerated container and a GPU benchmark row
- Destroy the instance

**Hook to module 7:** The container runs on a machine you rented and configured yourself. Module 7
hands it to platforms that manage that for you — and shows exactly what they charge for the
convenience.

---

## Notes for Phase 3 (Content Writing)

- **Word budget.** 6.1–6.3 at 1,200–1,600 words; 6.4 at 1,800–2,000. Module total ~6,000 words.
- **Cost discipline is a hard requirement, not a style note.** Every lesson from 6.3 opens with
  expected spend and closes with a destroy reminder. Use an identical, visually distinct callout
  each time.
- **Provider-neutral where possible.** Describe provisioning generically with one worked example on
  the provider used in module 7, so students only learn one console.
- **Do not narrate console click paths.** They rot fastest of anything in the course. Describe what
  to select and why; screenshot sparingly and date any screenshot.
- **Measure the strategy table** on the reference instance. Students reproduce it in exercise 4.
- **The two-track timeline diagram** (correct versus conflated readiness) is this module's key
  visual.
- **Free-tier path.** Verify a student can complete every exercise on free Colab, and document the
  differences where they exist.
- **Define on first use:** base image variants, multi-stage build, layer caching, build context,
  volume mount, GPU passthrough, container toolkit, liveness, readiness, warmup inference, cold
  start.
- **Callouts:** *Cost* (every lesson from 6.3), *Common mistake* (copying source before
  dependencies; baking a token; assuming GPU access; conflating liveness and readiness),
  *Coming up* (module 7 prices cold starts; module 8 wires these endpoints to a real
  orchestrator).

## Notes for Phase 4 (Assessment)

- Given a Dockerfile, identify layer-ordering and size problems and state the cost of each
- Given a deployment scenario, choose a weight strategy and defend it
- Given a container producing 3 tokens/sec on a rented GPU, diagnose the silent CPU fallback
- Given a description of an outage during a rolling update, identify the readiness misconfiguration
- Given a model, context length, and batch size, size the GPU
- Given an hourly rate and a work pattern, estimate cost — including the forgotten-instance case

## Open items

- **Choose the rental provider** used for the worked example, and use the same one in module 7 so
  students learn one console. RunPod is the natural choice since module 7 covers it regardless.
- **Colab's container story is limited** — it is not a general Docker host. Phase 3 must determine
  what a Colab-only student can actually do here and write an explicit alternative path for
  exercises 2–5, or state plainly that this module needs a rented instance and budget accordingly.
  Decide before writing 6.4.
- **Image transfer to the rented instance** — registry push versus build-on-host. Registry is more
  realistic and matches module 8; building on the host is faster for a lab. Phase 3 should pick
  one, and probably registry, since module 8 requires it anyway.
