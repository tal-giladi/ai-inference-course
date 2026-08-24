# Course Review Notes

**LLM Inference and Deployment** · Phase 5 review · 2026-08-21

Reviewed: 1 brief, 9 curriculum documents, 33 lessons, 9 assessments, 4 assets. 52 markdown files
plus 3 fixture/tooling files.

---

## Summary

The course is complete and internally consistent. Every module has a plan, lessons, and an
assessment; every course-level outcome is built and assessed; the running example carries through
all eight modules.

**Two structural defects were found and fixed during this review**, and **two open issues were
subsequently resolved by a lab-environment restructure** requested by the course owner. All four are
recorded below with what changed. **Four issues remain open** — two requiring a technical
run-through, and two that are policy decisions already decided.

The most important finding is not a defect: **the course's difficulty ramp and its cost ramp are
the same ramp**, and that is a genuine strength. Students learn the cheap, reversible things on
their own hardware before spending anything, and by the time they touch a paid endpoint they already
know how to tell whether it is working.

The restructure strengthened that property rather than compromising it. Total student spend fell
from $5–15 to **$3–8**, and the "rented GPU instance" requirement disappeared entirely — replaced by
free Google Colab for GPU measurement and a Hugging Face Inference Endpoint for real managed
deployment. The split fell along a line the material already implied: **container engineering is
testable on CPU; only GPU behaviour needs a GPU.**

---

## Defects found and fixed

### 1. The quantized artifact did not survive into deployment — FIXED

**The problem.** Module 4's lab produces GGUF variants (`Q8_0`, `Q4_K_M`), which is correct for the
CPU lab environment. Modules 6, 7, and 8 all deploy the vLLM server. **vLLM does not serve GGUF as
its primary path** — it expects AWQ or GPTQ.

So the course's central narrative device, "one model carried through every module," quietly broke
between modules 4 and 6. A student following the labs literally would arrive at module 6 with a
quantized model their server could not load, and the capstone memo — which asks them to recommend a
quantization level and deploy it — would be recommending something they never actually deployed.

Neither the module plans nor the lessons caught this, because each module was internally correct.
The defect lived in the seam.

**The fix.**
- Module 4, lesson 4.4: added a callout after Exercise 1 stating the format/engine pairing
  explicitly, with a table (llama.cpp→GGUF, vLLM→AWQ/GPTQ, ONNX Runtime→its own INT8), and
  establishing that "I quantized the model" is incomplete without naming the format and the engine
- Module 6, lesson 6.4: added **Exercise 0**, producing the AWQ variant on the rented GPU. This is
  the natural place for it — AWQ conversion needs a GPU, and module 6 is the first module that has
  one
- Course outline: the running-example table now shows the format change at modules 4 and 6

**Assessment:** this turned a defect into a teaching point. The format/engine pairing is a real
thing practitioners must know, and the course now teaches it explicitly rather than assuming it.

### 2. Referenced fixtures did not exist — FIXED

Lessons referenced four assets that had never been created: `eval-prompts.json` (30 prompts,
module 4), `score_eval.py` (5 references), the "supplied 50-request fixture" (modules 3 and 5), and
the setup guide (4 references, and a prerequisite for module 1).

The `assets/` directory did not exist at all.

**The fix.** All four created:

| Asset | Contents |
|---|---|
| `assets/setup-guide.md` | Environment, packages, model download, verification script, memory-bandwidth lookup table, physical-core-count commands, `results.md` template |
| `assets/eval-prompts.json` | 30 prompts in three categories with expected answers and scoring rules |
| `assets/score_eval.py` | Nine scoring rules, per-category reporting, comparison table generator |
| `assets/workload-fixture.json` | 50 requests, output lengths 12–512, deliberately right-skewed |

Two details worth recording:

- The verification script in the setup guide **prints the config values lesson 1.2 asks students to
  read**, and the guide tells students to trust their own values over the lesson's if the model card
  has changed. This makes the course robust to the model being updated
- The workload fixture's stated statistics were initially wrong (claimed mean 158.6, median 96,
  total 7,930). Recomputed from the actual data: **mean 144.8, median 90, total 7,241.** Corrected.
  Flagging this because it is exactly the error the course spends module 5 warning against, and a
  fixture whose own summary statistics are fabricated would be an unfortunate thing to ship

`score_eval.py`'s `generate()` is a deliberate `NotImplementedError` with guidance, because the call
differs by runtime. This is intentional, but see open issue 3.

---

## Consistency verification

| Check | Result |
|---|---|
| KV cache per token (28 KB / 28,672 bytes) | Consistent across 30 occurrences |
| Weight size (3.08 GB) | Consistent across 15 occurrences; no stray "3.1 GB" |
| FP16 decode ceiling (~16 tok/s at 50 GB/s) | Consistent across 4 occurrences |
| INT4 speedup claim | Consistently stated as **2.5–3.5×, never 4×**, in 6 places |
| TPOT off-by-one | Corrected consistently; appears as a taught error in modules 1, 5, and assessed in quiz 1 |
| Percentiles over means | Enforced throughout; no bare mean survives as a recommendation |
| Module durations | 45/45/50/50/45/45/50/60 = 390 min, all within CLAUDE.md's 30–60 min rule |
| Lessons per module | 4/4/4/4/4/4/4/5, all within the 3–5 rule |
| Lesson word counts | 33 lessons, 1,010–1,842 words, **all within the 1,000–2,000 target** |
| Concept→Example→Practice→Summary | Present in all 33 lessons |

### Numbers recomputed rather than asserted

Three sets of figures in the course came from actual computation during authoring rather than
estimation:

- **The continuous-batching comparison** (module 3, lesson 3.2) was simulated. This **corrected the
  module plan**, which had claimed a ~2–2.5× wall-clock gain for 8 requests in 8 slots. The
  simulation showed **1.00× wall-clock** in that case — utilization rises from 33.9% to 100%, but
  with no queue there is nothing to fill freed slots with. The lesson now teaches this distinction
  explicitly, and it is a better lesson than the original claim would have been. The 1.92× figure
  comes from the 24-request case, where a queue exists
- **The uniform-workload case** (1.00×) was verified, supporting the "continuous batching recovers
  variance waste and only that waste" point
- **All quiz arithmetic** was worked through, including the module 7 cost calculations (the
  1.69%-utilization case yielding $32.90/M against a $0.30/M API — a 110× factor)

---

## Learning objective coverage

All seven course-level outcomes are built and assessed. Verified module by module:

| Outcome | Built in | Assessed in | Status |
|---|---|---|---|
| 1. Measure inference properly | 1, 5 | Quiz 1 Q2/Q5/Q6/Q8, Quiz 5 Q1/Q6, capstone D2 | ✅ |
| 2. Predict memory fit | 1 | Quiz 1 Q3, Quiz 3 Q4, Quiz 6 Q5 | ✅ |
| 3. Export and run on ONNX Runtime | 2 | Quiz 2, all questions | ✅ |
| 4. Quantize and defend the trade | 4 | Quiz 4 Q5/Q6/Q7, capstone D4 | ✅ |
| 5. Serve via vLLM with continuous batching | 3, 6 | Quiz 3 Q1/Q2/Q6, Quiz 6 | ✅ |
| 6. Deploy to four targets | 6, 7, 8 | Quizzes 6/7/8, capstone D1 | ✅ |
| 7. Choose engine and target, justified | 2, 4, 5, 7, 8 | Quiz 7 Q8, Quiz 4 Q6, capstone D4 | ✅ |

**Every module LO maps to at least one lesson and at least one assessment question.** No orphans in
either direction.

### Assessment quality

The quizzes hold to CLAUDE.md Rule 5 — application over recall. Specific design choices worth
recording:

- **Deliberately impossible results appear twice.** Quiz 1 Q4 (22 tok/s against an 18 tok/s
  ceiling) and Quiz 4 Q4 (4.1× from INT4) both require the student to recognize that a *good*
  result is evidence of a *bad* measurement. These are the two best questions in the set
- **"Nothing is wrong" is a correct answer** in Quiz 5 Q3a, Quiz 5 Q7, and Quiz 8 Q3c. Recognizing
  a healthy system is a real skill and students are otherwise trained to always find a fix
- **Quiz 7 Q2 is the course's single most valuable question** — the full build-versus-buy analysis
  from traffic figures to a recommendation with a factor
- **Quiz 6 Q5** contains a trap worth noting: the KV cache (12.6 GB) dominates the weights (6 GB),
  so quantization alone does not solve the sizing problem. Students who reflexively answer
  "quantize" get it wrong

---

## Difficulty progression

The ramp is sound and runs along three axes simultaneously.

**Conceptual.** Modules 1–2 introduce one idea at a time with full worked examples. Modules 3–5
combine ideas and ask students to predict before measuring. Modules 6–8 give requirements and let
students build.

**Scaffolding.** Module 1 supplies complete, annotated, copy-pasteable code. Module 5 supplies a
harness skeleton with stated design requirements. Module 8 supplies five steps and a vocabulary
table.

**Cost and risk.** Zero through module 5. A few dollars in module 6, on a machine the student
provisions and destroys. More in module 7, across two platforms. Module 8 adds IAM and production
concerns.

**These three ramps are aligned, and that alignment is the course's best structural property.** A
student is never asked to spend money on a system they cannot yet diagnose — by module 6 they can
already read a throughput number and tell whether a GPU is actually being used.

### One deliberate discontinuity

The CPU→GPU transition at module 6 is abrupt: five modules on a laptop, then a rented instance.
This is a consequence of the CPU-first decision made in Phase 1, and it is the right trade —
accessibility for the first five modules matters more than a smooth hardware curve. Module 6 opens
by naming the cost explicitly, which is the correct mitigation.

---

## Gaps and redundancies

### Module 2 is the least integrated

ONNX Runtime is referenced only 12 times across the course, against 22–45 for every other module.
This is structural rather than accidental: **the ONNX artifact is a dead end.** It is exported in
module 2, benchmarked in module 5, and never deployed — modules 6–8 all serve vLLM.

This is defensible. Module 2's real job is teaching the graph/runtime separation, which makes
modules 3 and 6 comprehensible, and the CPU/edge deployment case is genuinely important even though
this course does not deploy to it. Lesson 2.4's closing section addresses this honestly by framing
ONNX Runtime and vLLM as tools for different workloads rather than as competitors.

**Not recommending a change**, but recording it: if a future revision needs to cut time, module 2 is
where the least would be lost, and if the course ever grows a ninth module, "deploying ONNX Runtime
to CPU/edge" would close the loop.

### Intentional redundancy, verified as intentional

Several ideas repeat deliberately, and the repetition is spaced and deepening rather than
duplicative:

- **The bandwidth ceiling** — derived in 1.2, applied in 2.4, re-derived per format in 4.1,
  diagnostic in 5.3. Each use adds something
- **Throughput versus latency** — named in 1.3, felt in 3.4, curved in 5.2, priced in 7.4
- **The cost of a cold start** — engineering problem in 6.4, business problem in 7.3, production
  problem in 8.4

No unintentional redundancy found.

### Coverage gap: no multi-GPU content

The course never addresses what happens when a model does not fit on one card. This is correct for
scope — the brief specifies a 1.5B model — and lesson 8.5 names it explicitly as a next step, with
the connection back to module 1's memory arithmetic. Recording it as a known boundary rather than a
gap.

---

## Open issues

Ordered by risk to a first delivery.

### 1. vLLM CPU fragility — RESOLVED

**Was:** module 3's lab installed vLLM locally and ran it on CPU. The CPU build is far less
exercised than the CUDA path and installs differently — and fails differently — on Windows, macOS,
and Linux. Every exercise in lesson 3.4 assumed it worked, and that assumption was untested.

**Resolved by removing the local install entirely.** Lesson 3.4 now has two explicit paths:

- **Path A (required) — local Docker, CPU.** vLLM runs from the official `vllm/vllm-openai` image.
  One command, identical environment on all three platforms, and the model cache is volume-mounted
  so nobody re-downloads 3 GB. Requires `--dtype float32`, since CPU FP16 support is limited
- **Path B (recommended) — Colab T4.** The same concurrency sweep on a free GPU, where the effect is
  an order of magnitude rather than merely visible

Path A alone reaches every conclusion in the lesson.

**This is better than the original design**, not merely safer. Running the server in a container
previews module 6 before students formally meet it, and it demonstrates the volume-mount weight
strategy from lesson 6.2 in use before it is taught. `vllm` is no longer in `requirements.txt`.

**One consequence to watch:** Path A's float32 numbers are **not** comparable to the FP16 PyTorch
baseline. Lesson 5.4 now carries an explicit callout about labelling that row, which is itself a
worked instance of the unstated-conditions error lesson 5.1 teaches.

**Still required before delivery:** confirm Docker Desktop's default memory limit is raised to 8 GB
on Windows and macOS — the setup guide instructs this, and it is the most likely remaining failure.

### 2. Example numbers are illustrative, not measured — HIGH

Several tables carry realistic-looking numbers that were not measured on a reference machine:

- Module 5, lesson 5.2's saturation curve (concurrency 1–50)
- Module 5, lesson 5.1's PyTorch/ONNX comparison
- Module 6, lesson 6.3's ~340 vs ~7 tok/s GPU/CPU contrast
- Module 4's expected evaluation shape

Each is flagged in its module plan with an instruction to replace with real data. **They are
plausible and internally consistent, but students will compare their own results against them.**

**Required before delivery:** designate a reference machine, document it, and run every example
measurement. Recommend a mid-range laptop rather than a workstation so student numbers land in a
comparable range.

### 3. `score_eval.py` has no working runtime adapter — MEDIUM

`generate()` raises `NotImplementedError` with guidance. This is a deliberate choice — the call
differs by runtime — but it means a student cannot run the module 4 evaluation without writing code
the lesson does not teach.

**Recommendation:** supply at least one working adapter (llama-cpp-python, since that is what the
GGUF lab produces), keeping the others as documented stubs. This is roughly 20 lines and removes a
real blocker from the module's most important exercise.

### 4. The module 6 Colab path — RESOLVED

**Was:** the outline offered Colab as an alternative for modules 6–7, but **Colab is not a Docker
host** — no daemon, no privileged access — so most of module 6's exercises could not run there.

**Resolved by splitting module 6's lab along the line the constraint actually draws**, rather than
picking one environment and compromising:

- **Track A — local Docker, CPU.** All container engineering: layer ordering and cache
  invalidation, image size, the three weight strategies, health versus readiness, cold-start
  composition. **None of this needs a GPU**, which is the observation that makes the split work
- **Track B — Colab, GPU.** GPU verification, the AWQ conversion (which needs a GPU to run), and the
  GPU benchmark row

Students build **two images** — a `python:3.10-slim` CPU image for local testing and a CUDA image
for the Hugging Face endpoint. Same Dockerfile structure, one line different.

**A second benefit:** track B now produces the AWQ variant and pushes it to the student's Hub
account, which is where defect 1 above (the GGUF/vLLM format seam) is actually closed. The two fixes
turned out to want the same lesson.

The rented-instance requirement is gone entirely. Module 6 costs nothing.

### 4b. Deployment environments consolidated — resolved alongside

Modules 6–8 previously assumed a generic rented GPU instance. They now use **Google Colab** (free,
GPU measurement) and **Hugging Face Inference Endpoints** (real managed deployment), which the
student already has an account for.

**A factual error was corrected in the process.** Lessons 7.2 and 7.4 instructed students to
*delete, not pause* their endpoints. That is wrong for Hugging Face: **pausing stops billing and
preserves the entire configuration.** Since the course's natural rhythm is to work for an hour and
return the next day, pausing is the correct habit and deleting is the wrong advice.

Both lessons now teach all three mechanisms — scale-to-zero, pause, delete — with the point that
**pausing does not depend on the scaling configuration being correct**, which is why it is the
habit rather than relying on scale-to-zero.

**New asset:** `assets/lab-environments.md` covers all four environments — setup, GPU verification,
the endpoint state table, pause/resume/delete, spend checking, and a session-end checklist.

**Budget revised from $5–15 to $3–8**, and the revision is downward because Colab absorbed the work
that previously needed a rented instance.

**RunPod** is now an optional extension in module 7 rather than a required deployment; the required
cold-start measurement uses the Hugging Face endpoint's scale-to-zero. Module 7's LO2 was reworded
accordingly — students must still *explain* the pod-versus-serverless trade, which is the assessed
skill.

### 5. Total duration is 6h30m against the brief's "~6 hours" — LOW, decided

Confirmed with the course owner during Phase 1. Recording it so the decision is not relitigated: the
per-module durations are honest and all sit within the 30–60 minute rule; the total is 8% over the
brief's approximate figure.

### 6. Version-sensitive content will rot — LOW, ongoing

Ranked by decay rate:

1. **Quantization tooling** (module 4) — fastest. Tool names, APIs, GGUF level naming
2. **vLLM flags** (module 3) — flag spellings change between releases
3. **Platform consoles and pricing** (modules 7, 8) — continuous
4. **ONNX toolchain** (module 2) — moderate

Mitigations are already in place: version-pinning callouts in modules 2, 3, and 4; a documented
fallback model for module 2; "teach the setting, not the flag spelling" throughout; dated pricing in
module 7; and lesson 8.1's translation table, which is deliberately about the durable pattern rather
than any console.

**Recommendation:** review modules 2, 3, 4, and 7 quarterly. Modules 1 and 5 are essentially
timeless — they are arithmetic and method.

---

## What is working well

Recorded so a future revision does not remove it by accident.

**The results file as narrative spine.** Started in module 1, added to in every module, submitted as
the capstone. It converts eight separate labs into one continuous investigation, and it is why the
capstone is a synthesis rather than a new project.

**Deliberately impossible results.** Two assessment questions and two lesson callouts train students
to distrust a result that is too good. This is a habit most engineers acquire slowly and expensively.

**"Nothing is wrong" as a valid answer.** Appears in three assessment questions and two lessons.
Module 5, lesson 5.3's case 2 — 66% of ceiling, cores at 40%, correct action is to stop — is the
clearest instance.

**The paired-scenario technique.** Module 4's exercise 4 (chatbot versus batch pipeline) and module
7's exercise 5 (100/day versus 100/second) both force students to reach two different answers from
one dataset. This teaches that "best" is a property of the use case more effectively than any
amount of explanation.

**Honest ranges instead of headline numbers.** The course never promises a speedup multiple. Module
2 says 1.3–2× and explains the variance; module 4 says 2.5–3.5× and explains the three reasons it is
not 4×. A student who under-performs a promised figure concludes they failed; a student who lands
inside a stated range concludes the theory held.

**The cross-module convergence in module 7, lesson 7.3.** Cold-start mitigation turns out to be
quantization (module 4), image size (module 6), and optimization level (module 2) — three techniques
taught for three unrelated reasons, converging on one operational problem. This is the moment the
course stops being a sequence of topics.

---

## Pre-delivery checklist

- [x] ~~Verify vLLM CPU path~~ — resolved: now runs from the official container (issue 1)
- [ ] **Designate a reference machine** and replace all illustrative numbers (issue 2)
- [ ] **Supply a working `generate()` adapter** in `score_eval.py` (issue 3)
- [x] ~~Resolve the Colab path for module 6~~ — resolved: lab split into local-Docker and Colab tracks; budget revised to $3–8 (issue 4)
- [ ] Test the module 2 export toolchain and publish the fallback model
- [ ] Test module 4's quantization tooling on Windows specifically
- [ ] Verify the module 8 fallback paths — both the CPU-instance option and the Hugging Face option
- [ ] Confirm Docker Desktop memory guidance (8 GB) is sufficient on Windows and macOS
- [ ] Verify the vLLM CPU container starts and serves on all three platforms
- [ ] Confirm current Hugging Face endpoint pricing and date it (modules 6, 7, and `lab-environments.md`)
- [ ] Run the full teardown checklists and confirm no orphaned resources
- [ ] Fix the backslash-escaped markdown in `brief/course-brief.md` (cosmetic, source file only)
