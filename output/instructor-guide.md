# Instructor Guide

**LLM Inference and Deployment** · For anyone delivering or maintaining this course

---

## Before you deliver anything

Four things must be done. They are detailed in `output/review-notes.md`; this is the short version.

1. **Verify vLLM on CPU** across Windows, macOS, and Linux. Module 3's entire lab depends on it, and
   it has not been tested. If it is unreliable, restructure lesson 3.4 around Colab before you
   teach it
2. **Designate a reference machine** and re-measure every example number. Several tables carry
   illustrative figures; students will compare their own results against them
3. **Write one working `generate()` adapter** in `assets/score_eval.py` — llama-cpp-python, since
   that is what module 4's lab produces. Roughly 20 lines, and it unblocks the module's most
   important exercise
4. **Decide the module 6 Colab question.** Colab is not a general Docker host. Either document a
   real alternative path or state that module 6 requires a rented instance and raise the stated
   budget

---

## Send the setup guide a week ahead

`assets/setup-guide.md` takes 15–30 minutes, mostly a 3 GB download.

**Students who skip it are blocked ten minutes into module 1**, because lesson 1.2 has them read
values out of the model's `config.json`.

The guide's verification script prints those values. Ask students to send you its output as
confirmation — it tells you their environment works and gives you their config numbers in case the
model card has changed since authoring.

---

## Teaching notes by module

### Module 1 — the module everything else rests on

The two ideas that must land: **prefill and decode are different phases with different
bottlenecks**, and **decode is memory-bandwidth-bound**.

If a student leaves without the second one, module 4 reads as magic and module 5's diagnosis is
guesswork.

**Time risk:** exercise 2's 2,048-token prompt is slow on CPU. Have students start it and read
ahead while it runs.

**Expect confusion at:** the TPOT off-by-one. Say out loud that the first token comes from prefill,
so it is not part of decode.

### Module 2 — the most fragile toolchain

**This is where a session most often derails.** The export depends on version alignment across four
packages.

Have the fallback pre-exported model ready and be willing to use it early. Losing twenty minutes to
a dependency conflict costs you the tuning lab, which is where the learning is.

**The point of the module is not ONNX.** It is that a model is a graph and the executor is a
separate, replaceable choice. That idea makes modules 3 and 6 comprehensible.

### Module 3 — protect lesson 3.2

Lessons 3.1 and 3.2 are a matched pair, problem then solution. Do not merge them or let 3.1 run
short — the 1.92× result only means something if students have just worked out that static batching
wastes two-thirds of the machine.

**The subtlety students miss:** with no queue, continuous batching raises utilization but not
wall-clock speed. The lesson makes this explicit with the 8-requests-in-8-slots case. Reinforce it,
because "continuous batching makes everything faster" is the wrong takeaway.

**On CPU:** the absolute numbers are unimpressive. Say so up front. The finding is the *shape* of
the curves, and the shapes reproduce.

### Module 4 — the second half matters more

The conversion is mechanical. **The evaluation is the module.**

Watch for students who read a few outputs, see fluent text, and conclude everything is fine. That is
precisely the failure mode the module exists to prevent — fluency survives long after capability
degrades.

**Do not let anyone leave believing INT4 gives 4×.** The lesson states 2.5–3.5× three times for this
reason.

The paired scenario in exercise 4 — chatbot versus batch pipeline — is where the real learning
happens. Make sure students actually reach two different answers.

### Module 5 — the module students undervalue

It looks like housekeeping. It is the module that makes modules 7 and 8 meaningful, because a cost
comparison built on casual measurements is worthless.

**Exercise 1 is the time risk.** Ten cells, two with 2,000-token prompts on CPU. If short on time,
cut to three variants for the summarization shape and keep all five for chat — the interesting
finding (the ranking changes between shapes) lives in the chat column.

**Make sure the ranking-change finding lands.** A student who reports one ranking has missed the
point.

### Module 6 — where money starts

Open with the cost. Close with the teardown. Every session, not just the first.

**Watch for silent CPU fallback.** It is the module's real trap: the container works, answers
correctly, and runs fifty times slower. Do not let anyone proceed past exercise 2 without both
verification checks passing.

**Exercise 0 (AWQ conversion) can run in the background** while students write the Dockerfile.

**The liveness/readiness distinction is the most transferable idea in the module.** It applies to
every slow-starting service, not just inference.

### Module 7 — the module they will use most

The cost arithmetic in lesson 7.4 is the single most professionally valuable thing in the course.

**Protect its time.** If the module runs long, trim 7.1, not 7.4.

**The utilization correction is the whole point.** Students will compute the 100% number and stop.
Push until they derive the real utilization from traffic figures and see the tenfold change.

**This module leaves the most things running.** Walk the teardown checklist item by item at the end,
and check again at the start of module 8.

### Module 8 — check quota weeks early

**Tell students to check GPU quota when module 6 starts, not when module 8 does.** Increases take
days. This is the single most common way a final module fails.

Have the CPU fallback path ready and present it as a first-class alternative, not a consolation.

**Reserve real time for lesson 8.5.** Students need to leave understanding the capstone. If the
module runs long, trim 8.2.

---

## Common student misconceptions

Ranked by how often they appear:

| Misconception | Where it is addressed | Watch for it in |
|---|---|---|
| "Long prompts are slow" (conflating prefill and decode) | 1.1 | All of module 1 |
| Reporting a mean latency | 1.3, 5.1 | Every lab write-up |
| TPOT divided by all output tokens | 1.4 | Module 1, quiz 1 |
| "Quantization makes the arithmetic faster" | 4.1 | Module 4 |
| Expecting 4× from INT4 | 4.1, 4.4 | Module 4 |
| "Continuous batching makes requests faster" | 3.2 | Module 3 |
| Judging quantization quality by reading outputs | 4.4 | Module 4 |
| Assuming the GPU is being used | 2.2, 6.3 | Module 6 |
| Computing cost at 100% utilization | 7.4 | Module 7, capstone |
| Tuning before diagnosing | 5.3 | Modules 5–8 |
| Alerting on GPU utilization | 8.3 | Module 8 |

---

## Grading the capstone

**The memo carries 30% and is where the differentiation is.**

The test is simple: **pick any claim in the memo and try to trace it to a number in the results
table.** If you cannot, it is unsupported.

**Full marks for a memo that:**
- Cites specific measurements for every claim
- Ties each to a specific requirement from the scenario
- Identifies a conflict between requirements and resolves it
- Explains why rejected options were rejected

**Do not reward** a recommendation that matches your own preference but cites nothing. **Do reward**
a recommendation you disagree with that is fully evidenced — that is the point of the assessment.

**The most common failure is deliverable 3**: computing cost at 100% utilization and comparing
against a commercial API. The scenario gives enough information to derive the real utilization
(~24%), and doing so changes the answer substantially.

**Acknowledged gaps cost very little. Fabricated numbers cost the deliverable.** Make this explicit
when you assign the capstone — students under time pressure will otherwise invent a plausible figure
rather than admit a missing measurement.

---

## Maintenance schedule

Ranked by decay rate:

| Content | Review | Why |
|---|---|---|
| Module 4 quantization tooling | Quarterly | Tool names, APIs, and GGUF level naming change fastest |
| Module 7 platform pricing and consoles | Quarterly | Prices change continuously; dated in the lesson |
| Module 3 vLLM flags | Quarterly | Flag spellings change between releases |
| Module 2 ONNX toolchain | Every 6 months | Moderate; fallback model mitigates |
| Module 8 cloud consoles | Every 6 months | The five-step pattern is durable; the UIs are not |
| Modules 1 and 5 | Annually | Essentially timeless — arithmetic and method |

**When updating:** the lessons deliberately teach settings rather than flag spellings, and patterns
rather than console click-paths. Preserve that when you revise — a lesson that names a concept
degrades gracefully; one that narrates a UI becomes wrong silently.

---

## If you have less time

The course is 6h30m. Compressions in order of least damage:

1. **Trim module 2 to 30 minutes** — merge lessons 2.1 and 2.2, keep the export and tune lab. Module
   2 is the least referenced by the rest of the course
2. **Cut module 5's summarization shape to three variants** — keeps the ranking-change finding
3. **Make module 8's hyperscaler comparison (8.2) a handout** rather than taught content
4. **Drop the module 7 persistent-pod deployment**, keeping serverless and the managed endpoint —
   the cost arithmetic survives with three rows instead of four

**Do not cut:** module 1 (everything rests on it), lesson 3.2 (the module's payoff), module 4's
evaluation (the module's actual subject), or lesson 7.4 (the most professionally valuable content in
the course).
