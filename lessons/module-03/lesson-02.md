# Lesson 3.2 — Continuous Batching

**Module 3: vLLM and Continuous Batching** · 12 minutes · CPU

---

## Introduction

Lesson 3.1 ended with 33.9% utilization and an obvious diagnosis: slots free up and nothing takes
them.

The fix is exactly what you would guess, and this lesson is mostly about being precise regarding
what it does and does not buy you — because the naive version of the answer is wrong in an
instructive way.

## The idea

> **Continuous batching**: the moment a request finishes, a waiting request takes its slot — on
> the very next step. The batch is never drained and refilled. It is continuously topped up.

You will also see it called **in-flight batching** or **iteration-level scheduling**. The last name
is the most informative, because it says what actually changed:

**The scheduler makes a decision every iteration, not once per batch.**

Before each forward pass, the scheduler asks three questions:

1. Did anything finish?
2. Is there room in the running set?
3. Is there memory for another sequence's KV cache?

If the answers allow it, waiting requests join immediately. Every step, the batch is as full as
memory permits.

## Running the numbers

Take the exact workload from lesson 3.1 and simulate it. Here is the scheduler, in ten lines —
check it yourself rather than trusting the result:

```python
def simulate(lengths, capacity):
    """Return (wall-clock steps, slot-steps consumed)."""
    queue = list(lengths)
    running = []
    steps = slot_steps = 0

    while queue or running:
        while queue and len(running) < capacity:   # top up
            running.append(queue.pop(0))
        slot_steps += len(running)                 # only occupied slots work
        running = [r - 1 for r in running]         # everyone produces a token
        running = [r for r in running if r > 0]    # finished ones leave
        steps += 1

    return steps, slot_steps
```

### Case A: eight requests, eight slots

```
lengths  = [20, 35, 50, 80, 120, 200, 350, 500]
capacity = 8
useful   = 1,355 tokens

static:      500 steps,  4,000 slot-steps,  33.9% utilization
continuous:  500 steps,  1,355 slot-steps,  100% utilization
```

Look carefully at that result, because it contains the lesson's most important subtlety.

**Utilization went from 34% to 100%. Wall-clock time did not change at all.** Both take 500 steps.

Why? Because there were exactly eight requests and eight slots. **Nothing was waiting.** Continuous
batching freed up capacity — but there was no queue to fill it from, so the freed capacity sat
idle instead of computing padding. The 500-token request still takes 500 steps either way.

> **⚠️ Common mistake: expecting continuous batching to speed up an existing batch**
>
> It does not make any individual request faster. It makes **freed capacity available to other
> requests**. If there are no other requests, there is nothing to gain in wall-clock terms.

### Case B: twenty-four requests, eight slots

Now give it a queue. Same eight length values, three times over:

```
useful = 4,065 tokens

static:      1,500 steps,  12,000 slot-steps,  33.9% utilization
continuous:    780 steps,   4,065 slot-steps,  100% utilization

wall-clock speedup: 1.92x
```

There it is. With a queue to draw from, the recovered capacity does real work, and the same
workload completes in roughly half the time on the same hardware.

Static batching had to run three separate batches, each waiting for its own 500-token straggler:
`3 × 500 = 1,500` steps. Continuous batching kept all eight slots busy until the work ran out,
finishing in 780 — the extra 780 − 508 steps being the tail, where the queue has emptied and the
last long requests run with fewer than eight slots occupied.

### Case C: the uniform workload

Twenty-four requests, all exactly 100 tokens:

```
static:      300 steps,  100% utilization
continuous:  300 steps,  100% utilization

speedup: 1.00x
```

**No improvement whatsoever.** There was no variance-driven waste, so there was nothing to
recover.

This is the result to remember. Continuous batching does not make batching better in general. It
recovers **one specific kind of waste** — the waste caused by requests in a batch finishing at
different times. Where that waste does not exist, the technique does nothing.

## The picture

Redraw lesson 3.1's timeline with the same eight rows.

In the static version, each row was solid while working and hatched while idling in place. In the
continuous version, **the hatched regions are gone** — the instant a row's request finishes, a new
request occupies that row and the shading continues unbroken.

Two diagrams, identical layout, one with holes and one without. That pairing is the whole concept.

## What it costs

Continuous batching is not free, and the honest accounting matters.

**Throughput rises substantially.** Demonstrated above.

**Per-request latency usually rises slightly.** More requests share the machine's memory
bandwidth, so each individual one advances a little more slowly.

**Tail latency improves considerably.** Requests stop waiting for *unrelated* requests to finish.
In the static case, a 20-token question submitted just after a 500-token batch started had to wait
for that entire batch. Now it does not.

So: median latency may get slightly worse, p99 latency gets much better, and throughput goes up.
This is module 1, lesson 1.3's throughput-versus-latency tension, arriving with real numbers.

## Why this needs the next lesson

Admitting a request mid-flight means finding it KV cache memory **right now**, in whatever amount
it needs, without disturbing the sequences already running.

Traditional allocation cannot do that. If you preallocate fixed-size cache slots, you must reserve
space for the maximum possible sequence length in every slot — which means very few slots, which
defeats the entire purpose.

Continuous batching is only practical if memory can be allocated in small pieces, on demand. That
is what lesson 3.3 is about, and it is why these two ideas always appear together.

## Practice

### 1. Predict before you calculate

Would continuous batching help a workload of 16 requests, all exactly 200 tokens, with 8 slots?

<details>
<summary>Answer</summary>

**Barely — a 1.00× speedup.**

Static: two batches of 8, each running 200 steps = 400 steps, 100% utilization.
Continuous: 8 slots busy for 400 steps = 400 steps, 100% utilization.

Zero variance means zero recoverable waste. If you predicted a large gain, you have found a real
gap worth closing: continuous batching recovers variance waste specifically, and nothing else.
</details>

### 2. Calculate

A queue of 20 requests with output lengths `[50, 400, 60, 55, 380, 45, 70, 420, 50, 65, 400, 55,
48, 390, 62, 58, 410, 52, 44, 395]` and a running set capped at 4.

Estimate the step count under both schemes.

<details>
<summary>Answer</summary>

Static: five batches of 4. Each batch's length is its longest member. Grouping in order, the
batch maxima are 400, 380, 420, 400, and 410 → **2,010 steps**.

Continuous: total useful tokens = 3,509. With 4 slots always full, the floor is
`3,509 ÷ 4 ≈ 878` steps, plus a tail where the queue empties — call it **roughly 900–950 steps**.

About a **2.2× improvement**, driven by the fact that this workload alternates short and long
requests, which is high variance.
</details>

### 3. Reason about latency

Continuous batching improved your throughput by 1.92×. Did every user's request get faster?

<details>
<summary>Answer</summary>

**No.**

Users who would have waited for an unrelated batch to drain before their request even started are
dramatically better off — their queueing time collapsed.

A user whose request was already running in the first batch may be slightly *worse* off, because
they now share bandwidth with a fuller set of neighbours for longer.

Throughput and per-request latency are different quantities that can move in different directions.
A 1.92× throughput gain is not a 1.92× latency improvement for anybody.
</details>

## Key takeaways

- Continuous batching schedules **per iteration**, not per batch
- Freed slots refill immediately, so the batch stays full
- It recovers waste caused by **output-length variance** — and only that waste
- With no queue, it raises utilization but not wall-clock speed
- With a queue, our example workload completed **1.92× faster** on the same hardware
- On a uniform workload it does **nothing** — 1.00×
- Throughput rises; tail latency falls; median latency may rise slightly
- It requires on-demand KV cache allocation, which is the next lesson

## What's next

Slotting a new request into a running batch means finding it cache memory instantly. Reserving
maximum-length space per slot makes that impossible.

The fix borrows an idea from operating systems, and it is the reason modern LLM serving is
affordable at all.
