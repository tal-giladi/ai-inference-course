# Module 3 — vLLM and Continuous Batching

**Module plan — Phase 2 (Module Architecture)**

**Duration:** 50 minutes | **Hardware:** Local Docker (CPU) + Colab (GPU) | **Prerequisites:** Modules 1–2

---

## Module Purpose

Modules 1 and 2 measured one request at a time. That is not what servers do, and the difference
is not a detail — it is the difference between an idle GPU and a paid-for one.

This module explains why a purpose-built LLM server outperforms the obvious approach by a large
factor at concurrency, through two ideas: **continuous batching** (scheduling) and
**PagedAttention** (memory). Both are solutions to waste, and the module is structured to make
students feel the waste before seeing the fix.

It also delivers the artifact the rest of the course deploys. From module 6 onward, "the server"
means the vLLM server built here.

## Module Learning Objectives

- **LO1** — Explain how PagedAttention manages KV cache memory, and why it eliminates the waste
  that fixed-size cache allocation creates.
- **LO2** — Describe continuous batching and calculate the throughput difference it makes versus
  static batching for a workload with varied output lengths.
- **LO3** — Launch a vLLM server exposing an OpenAI-compatible API and drive it with concurrent
  clients.
- **LO4** — Configure the scheduler and memory settings for a target latency or a target
  throughput, and articulate why you cannot have both.

## Lesson Sequence

| # | Lesson | Time | Serves | Depends on |
|---|--------|------|--------|-----------|
| 3.1 | The Waste in the Obvious Approach | 12 min | LO2 (motivation) | Module 1 |
| 3.2 | Continuous Batching | 12 min | LO2 | 3.1 |
| 3.3 | PagedAttention | 12 min | LO1 | 3.2, Module 1 KV cache |
| 3.4 | Lab — Serve It | 14 min | LO3, LO4 | all |
| | **Total** | **50 min** | | |

3.1 and 3.2 are deliberately a matched pair — problem, then solution. Do not merge them; the
throughput calculation in 3.2 only lands if students have just worked out how much time the naive
approach wastes.

**Hardware note.** Lessons 3.1–3.3 need no GPU. Lesson 3.4 splits into two explicit paths:
**Path A (required)** runs vLLM from the official container on local Docker, CPU — this avoids the
platform-specific fragility of installing the CPU build directly, and previews module 6.
**Path B (recommended)** repeats the concurrency sweep on a free Colab T4, where the effect is an
order of magnitude rather than merely visible. Path A alone reaches every conclusion.

---

## Lesson 3.1 — The Waste in the Obvious Approach

**Time:** 12 minutes | **Objective:** motivates LO2

### Concept

Pose the engineering problem directly: fifty requests arrive at once and you have one GPU. What
do you do?

**Option one — one at a time.** Correct, simple, and it wastes almost the entire machine. Module 1
established that decode is memory-bandwidth-bound: reading all the weights to produce one token.
Reading those same weights to produce *fifty* tokens for fifty different requests costs barely
more. Serially, you pay the weight-reading cost fifty times for no additional output.

**Option two — static batching.** Group requests, run them together, return the batch. This is
what any reasonable engineer tries next, and it is a large improvement — but it has a flaw that
is invisible until you look at the shape of real traffic.

**The flaw: requests in a batch finish at different times.** Batch eight chat requests. One
answers in 20 tokens, another rambles for 500. Static batching runs the batch until the *longest*
member finishes. The request that finished at token 20 sits in its slot for another 480 steps,
computing padding, holding memory, producing nothing. Its user has been waiting the whole time.

State the consequence plainly: with static batching, **your effective batch size decays over the
life of the batch.** You start with eight useful slots and end with one, and you paid for eight
the entire time.

### Example

Work the arithmetic — this is the module's motivating number and must be concrete.

Eight requests, output lengths: 20, 35, 50, 80, 120, 200, 350, 500 tokens.

```
useful tokens produced      = 20+35+50+80+120+200+350+500 = 1,355
batch runs until the longest finishes = 500 steps
slot-steps paid for         = 8 slots x 500 steps         = 4,000
utilization                 = 1,355 / 4,000               ≈ 34%
```

Two-thirds of the machine's time computed nothing. Then draw the picture the numbers describe: a
timeline, eight rows, each row shaded while it works and hatched while it idles in place — a
staircase of waste with one long bar at the bottom holding everything hostage.

Add the latency observation: the 20-token request took as long as the 500-token one, from its
user's point of view. The fastest request got the slowest experience.

### Practice

Students compute utilization for two more workloads, then draw the conclusion themselves:

1. Eight requests, all exactly 100 tokens. *(1,000 ÷ 800... — the trap. Correct: 800 useful,
   8 × 100 = 800 paid, 100% utilization.)*
2. Eight requests: seven at 30 tokens, one at 600. *(810 useful, 4,800 paid ≈ 17%.)*

Then the question that generalizes it: *what property of the workload determines how badly static
batching wastes?* Answer: the **variance** in output length, not the average. Uniform workloads
batch beautifully. Chat, which has enormous output-length variance, batches terribly. Note that
classification workloads (module 1, exercise 4) are nearly uniform, which is one more reason they
suit a different engine entirely.

### Summary

- Serial serving wastes bandwidth: the weights get re-read for every request
- Static batching helps, but runs until the longest member finishes
- Finished requests hold their slots, computing padding and blocking their own completion
- Waste scales with output-length variance; chat workloads are the worst case
- The example workload achieved 34% utilization — the machine idled two-thirds of the time

**Hook to 3.2:** The waste has an obvious shape: a slot frees up and nothing takes it. So let
something take it.

---

## Lesson 3.2 — Continuous Batching

**Time:** 12 minutes | **Objective:** LO2

### Concept

> **Continuous batching**: the moment a request finishes, a waiting request takes its slot — on
> the very next step. The batch is never drained and refilled; it is continuously topped up.

Also called in-flight batching or iteration-level scheduling. The name to remember is the last
one, because it says what changed: **the scheduler makes a decision every iteration**, not once
per batch.

How it works, in the amount of detail this course needs:

- The server keeps a queue of waiting requests and a set of running ones
- Before each forward pass, the scheduler asks: did anything finish? is there room? is there
  memory?
- If yes, waiting requests join the running set immediately
- Every step, the batch is as full as memory allows

**Why this needs the next lesson.** Slotting a new request in requires memory for its KV cache,
right now, in whatever shape it needs. Fixed-size preallocated cache slots cannot do that — you
would have to reserve maximum-length space per slot, which means very few slots. Continuous
batching is only practical if memory can be allocated in small pieces on demand. That is
PagedAttention, and it is why these two ideas always appear together.

**The trade, stated honestly.** Continuous batching raises throughput enormously. It does not
lower per-request latency — it usually raises it slightly, because more requests share the
machine's bandwidth. The win is that requests stop waiting for *unrelated* requests to finish.
Tail latency improves; median latency may not.

### Example

Rerun the exact 3.1 workload under continuous batching so the two numbers sit side by side.

With a queue of waiting requests and a running set capped at 8, finished slots refill each step.
Total steps needed ≈ total useful tokens ÷ 8, plus the tail where the queue empties and the long
request runs alone:

```
static batching      1,355 useful tokens / 4,000 slot-steps   ≈ 34%
continuous batching  1,355 useful tokens / ~1,700 slot-steps  ≈ 80%
```

**Content Writer:** simulate this properly rather than asserting it — write the ten-line
scheduling loop, run it, and report what it says. The ratio should be roughly 2–2.5x; publish
whatever the simulation actually produces, and show the loop so a skeptical student can check it.
Note that the tail (the 500-token request finishing alone) is what keeps it below 100%, and that
larger queues push it higher.

Then the timeline picture again: same eight rows, but now finished rows are immediately replaced
by new work. The hatched idle regions from 3.1's diagram are gone. Two diagrams, same layout,
before and after — this pairing carries LO2 better than the prose.

### Practice

1. **Predict.** Before reading the number: does continuous batching help workload 1 from lesson
   3.1 (all requests exactly 100 tokens)? *Answer: barely — it was already at 100%. Continuous
   batching recovers variance-driven waste, and there is none. Students who predicted a big gain
   have found a real gap in their understanding.*
2. **Calculate.** Given a queue of 20 requests with listed output lengths and a running set capped
   at 4, estimate the step count under both schemes and the ratio between them.
3. **Reason about latency.** *Continuous batching improved throughput 2.4x. Did every user's
   request get faster?* Model answer: no. Users who would have waited for an unrelated batch to
   drain are much better off. A user already in the first batch may be slightly worse off, sharing
   bandwidth with more neighbours. Throughput and per-request latency are different quantities —
   which is module 1, lesson 1.3, arriving with consequences.

### Summary

- Continuous batching schedules per iteration, not per batch
- Freed slots refill immediately, so the batch stays full
- It recovers waste caused by output-length variance — and only that waste
- Throughput rises sharply; median latency may rise slightly while tail latency falls
- It requires on-demand KV cache allocation, which is the next lesson

**Hook to 3.3:** Admitting a request mid-flight means finding it KV cache memory instantly, in the
right amount. The traditional approach — reserve maximum-length space per slot — makes that
impossible. The fix borrows an idea from operating systems.

---

## Lesson 3.3 — PagedAttention

**Time:** 12 minutes | **Objective:** LO1

### Concept

Start from module 1's formula. KV cache grows per token. A server does not know in advance how
long a response will be, so the naive allocation is: reserve enough for the maximum possible
length, per request.

**Do the damage arithmetic** — this is the lesson's core and should be a callout:

```
max_model_len = 4,096 tokens
KV per token (Qwen2.5-1.5B, FP16) ≈ 28 KB      [from module 1, lesson 1.2]
reserved per slot = 4,096 x 28 KB ≈ 112 MB
typical actual use = 300 tokens ≈ 8.4 MB
waste per slot ≈ 93%
```

At 93% waste, a machine with room for 100 slots' worth of cache holds about 7 real conversations.
That is the constraint that made LLM serving expensive before this was solved.

**The operating-system idea.** Programs get memory in fixed-size pages that need not be
contiguous, with a table mapping the program's view onto scattered physical pages. Nothing is
reserved for what a program *might* use.

> **PagedAttention** applies this to the KV cache. Cache lives in fixed-size blocks — a small
> number of tokens each. A sequence gets a block table mapping its logical token positions onto
> physical blocks anywhere in memory. New blocks are allocated only when the current one fills.

What this buys:

- **Reservation disappears.** A 300-token conversation occupies ~300 tokens of blocks
- **Internal waste is bounded** by one partly-filled block per sequence, not by the gap between
  actual and maximum length
- **External fragmentation disappears**, because all blocks are the same size and any free block
  fits any sequence
- **Blocks can be shared.** Two requests with the same prompt prefix — a common system prompt, a
  few-shot preamble, a branching sample — point at the same physical blocks until they diverge,
  then copy on write

The last point deserves its own beat. Prefix sharing is why serving many requests that share a
long system prompt is far cheaper than it looks, and it is a real production lever students will
use later.

**Do not teach the attention kernel.** Students need the memory model, not how attention reads
scattered blocks. If a draft starts explaining gather operations, cut it.

### Example

A worked memory-layout walkthrough. Block size 16 tokens. Three sequences of 35, 8, and 100
tokens. Show each one's block table and count blocks used:

```
seq A  35 tokens  -> 3 blocks (48 token capacity, 13 wasted)
seq B   8 tokens  -> 1 block  (16 capacity, 8 wasted)
seq C 100 tokens  -> 7 blocks (112 capacity, 12 wasted)
total 11 blocks = 176 tokens of capacity for 143 tokens of content -> 81% efficient
```

Contrast with reservation: three slots × 4,096 = 12,288 tokens reserved for the same 143 tokens
of content, ~1% efficient. The two numbers side by side are the lesson.

Then the sharing case: sequences A and B begin with the same 200-token system prompt. Draw both
block tables pointing at the same physical blocks for the shared prefix, diverging after.

### Practice

1. **Block arithmetic.** Block size 16. Sequences of 10, 47, and 130 tokens. How many blocks each?
   How many tokens wasted? *(1, 3, 9 blocks; 6, 1, 14 wasted.)*
2. **Capacity planning, connecting to module 1.** A GPU has 8 GB free after weights. KV is 28 KB
   per token. How many total tokens of cache fit? At an average conversation of 400 tokens, how
   many concurrent conversations? *(≈ 285,000 tokens; ≈ 700 conversations.)* Then: how many under
   4,096-token reservation? *(≈ 70.)* The 10x gap is the whole module in one comparison.
3. **Block size judgment.** *Would a block size of 1 token be ideal, since waste would be zero?*
   Model answer: no. Smaller blocks mean more blocks, larger block tables, and more indirection
   per attention step. Real implementations pick 16 or 32 as a balance. This is a good instinct
   to reward and then correct.

### Summary

- Reserving maximum-length KV cache per slot wastes roughly 90% of it
- PagedAttention stores cache in fixed-size blocks with per-sequence block tables, allocated on
  demand
- Waste falls to at most one partial block per sequence
- Identical blocks can be shared across requests, making shared prefixes nearly free
- More cache capacity means more concurrent requests, which is what makes continuous batching pay

**Hook to 3.4:** Both ideas are now clear. Start the server that implements them and watch
throughput and latency move in opposite directions on your own machine.

---

## Lesson 3.4 — Lab: Serve It

**Time:** 14 minutes | **Objectives:** LO3, LO4

### Concept

Three things before the terminal.

**The OpenAI-compatible API.** vLLM serves the same request and response shapes as the commercial
API students have already used. This is not a convenience feature — it means existing clients,
SDKs, and tools work unchanged, and it makes the build-versus-buy comparison in module 7 an
apples-to-apples swap of a base URL. Compatibility with an established interface is worth more
than a better interface.

**The settings that matter**, named with what each one trades:

| Setting | Controls | The trade |
|---------|----------|-----------|
| GPU memory utilization | Fraction of VRAM given to weights + cache | Higher = more concurrency, less headroom before OOM |
| Max concurrent sequences | Cap on the running set | Higher = more throughput, more per-request latency |
| Max model length | Longest sequence accepted | Lower = more cache blocks free for concurrency |

Say explicitly that these interact: max model length bounds the worst case, which determines how
many sequences can be admitted, which determines throughput. They are three views of one memory
budget.

**Content Writer:** name the exact current flags and verify them against the vLLM version you pin.
The concepts are stable; the flag spellings change between releases. Pin a version, state it, and
prefer describing the setting over quoting a command line that will rot.

### Example

A complete server launch with every flag explained, then a client call showing the request and
response, then the same call from the OpenAI SDK with only the base URL changed — that last one
makes the compatibility point better than any paragraph.

Include reading the server's own metrics output: running sequences, waiting queue depth, KV cache
utilization. These are the numbers module 8 puts on a dashboard, so introduce them here.

### Practice

**1 — Start it and call it.** Launch vLLM serving Qwen2.5-1.5B. Send one request. Confirm a
response. Then send the identical request through the OpenAI SDK pointed at your own server.

**2 — The concurrency sweep.** *This is the module's central experiment.* Send a fixed workload —
50 requests with deliberately varied output lengths, supplied — at concurrency 1, 5, 10, 25, and
50. For each, record aggregate throughput (tokens/sec) and per-request latency percentiles.

Chart both against concurrency on one plot with two y-axes. *Expected shape: throughput rises
steeply, then flattens; p50 latency rises gently, then steeply.* The crossing region is the
knee — the most useful operating point, and the exact object module 5 formalizes as a saturation
curve.

Have students mark the knee on their own chart and write down the concurrency it sits at. That
number is theirs, from their hardware, and module 5 asks for it again.

**3 — Watch the scheduler.** During the concurrency-50 run, watch the server's metrics. Record
maximum running sequences, maximum queue depth, and peak KV cache utilization. Then connect it
back: *if KV cache utilization hit 100%, what limited your throughput — compute or memory?* This
is the diagnostic reasoning module 5 systematizes.

**4 — Tune for a goal (LO4).** Two configurations, same hardware:

- **Latency-first:** low max concurrent sequences. Measure p50 and p99.
- **Throughput-first:** high max concurrent sequences, high memory utilization. Measure aggregate
  tokens/sec.

Record both. Then write two sentences: which configuration would you deploy for an interactive
chat product, and which for an overnight batch summarization job? The point is not that one
configuration is better — it is that the question is unanswerable without knowing the workload.

### On the CPU path

vLLM on CPU is slow, and the absolute numbers will be unimpressive. Say so in the lesson. The
*shapes* — throughput rising then flattening, latency turning up at the knee — are the finding,
and they reproduce on CPU. The guided GPU demo shows the same curves where the effect is
dramatic. A student who runs only the CPU path must still be able to complete every exercise and
draw every conclusion; Phase 3 should verify this by running it that way.

### Summary

- vLLM serves an OpenAI-compatible API, so existing clients and the module 7 cost comparison work
  unchanged
- Concurrency, memory utilization, and max length are three views of one memory budget
- Throughput rises with concurrency and flattens; latency rises and then climbs sharply
- The knee is your operating point, and you choose which side of it to sit on deliberately
- There is no configuration that is best for both interactive and batch workloads

**Hook to module 4:** Everything so far made better use of the memory bandwidth you have. Module 4
does the other thing: makes the model itself smaller, so there is less to move.

---

## Notes for Phase 3 (Content Writing)

- **Word budget.** 3.1–3.3 at 1,300–1,700 words; 3.4 at 1,800–2,000. Module total ~6,500 words.
- **The two timeline diagrams are the module's most valuable asset.** Same layout, static versus
  continuous, idle regions visible in one and absent in the other. Describe them precisely enough
  to render, and place them adjacently.
- **Run the simulation.** The 3.2 throughput comparison must come from an actual scheduling loop
  the lesson shows, not an asserted multiple.
- **Version-pin vLLM** and prefer setting names over exact flag spellings.
- **Do not teach attention internals** in 3.3. Memory model only.
- **Define on first use:** static batching, continuous batching, iteration-level scheduling,
  scheduler, running set, queue depth, PagedAttention, block, block table, internal and external
  fragmentation, copy-on-write, prefix sharing, OpenAI-compatible API, knee, saturation.
- **Callouts:** *Formula* (the 93% reservation waste), *Common mistake* (expecting continuous
  batching to help uniform workloads; reading a throughput gain as a latency gain), *Coming up*
  (module 5 formalizes the saturation curve, module 6 containerizes this server, module 7 prices
  it), *Version warning*.

## Notes for Phase 4 (Assessment)

- Given a workload with listed output lengths, compute static-batching utilization
- Given the same workload, predict whether continuous batching helps and by roughly how much —
  including a uniform workload where the honest answer is "barely"
- Given VRAM free, KV-per-token, and average conversation length, compute concurrent capacity
  under both paged and reserved allocation
- Given a latency requirement and a throughput requirement that conflict, state which settings you
  would change and what you would give up
- Given server metrics showing KV cache at 100% and queue depth rising, diagnose the bottleneck

## Open items

- **vLLM CPU support is the module's biggest execution risk.** It exists but is less exercised
  than the CUDA path, and installation can be awkward. Phase 3 must test the CPU path end to end
  on all three platforms and, if it proves unreliable, fall back to a Colab-based lab with a
  recorded walkthrough — while keeping every exercise completable. Decide this before writing 3.4,
  because it changes the lesson's structure.
- **The 50-request workload file** with varied output lengths must be supplied as a fixture, not
  described. Same fixture reused in module 5 so numbers stay comparable across modules.
