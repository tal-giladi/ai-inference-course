# Module 3 Quiz — vLLM and Continuous Batching

**8 questions · ~25 minutes · Open notes**

---

## Question 1 — Calculation

Four requests are served with static batching, capacity 4. Their output lengths are:

```
40   60   90   300
```

**a)** How many useful tokens are produced?
**b)** How many slot-steps do you pay for?
**c)** What is the utilization?
**d)** Which request had the worst experience relative to the work it required, and why?

---

## Question 2 — Prediction with reasoning

You switch a workload from static to continuous batching, capacity 8.

For each case, predict the wall-clock improvement and justify it in one sentence.

**a)** 8 requests, all exactly 150 tokens. No queue.
**b)** 8 requests with lengths `[15, 20, 25, 30, 400, 410, 420, 430]`. No queue.
**c)** 200 requests with widely varying lengths, arriving continuously.

---

## Question 3 — Multiple choice

Which property of a workload determines how much continuous batching improves throughput?

- **A.** The average output length
- **B.** The variance in output length
- **C.** The total number of requests
- **D.** The average prompt length

---

## Question 4 — Calculation

A GPU has **12 GB free** after loading weights. KV cache is **28 KB per token**. Average
conversation length is **500 tokens**. `max_model_len` is **8,192**.

**a)** How many total tokens of cache fit?
**b)** How many concurrent conversations under PagedAttention?
**c)** How many under fixed reservation at `max_model_len`?
**d)** State the ratio and explain in one sentence why it is so large.

---

## Question 5 — Calculation

Block size is 16 tokens. Compute blocks used and tokens wasted for sequences of:

- 33 tokens
- 80 tokens
- 200 tokens

---

## Question 6 — Diagnosis

Your vLLM server shows, under load:

```
running sequences:     6
waiting queue depth:   19
KV cache utilization:  100%
GPU compute util:      31%
```

**a)** What is limiting throughput?
**b)** Name three changes that would help, and state what each costs.
**c)** Which one increases capacity rather than merely rationing it?

---

## Question 7 — Scenario

You are asked to configure one vLLM deployment that must serve **both**:

- An interactive chat interface where users watch text stream in
- An overnight batch job summarizing 50,000 documents

Your colleague suggests finding "the optimal settings."

Write a two-sentence response.

---

## Question 8 — Short answer

Your application sends every request with the same 800-token system prompt, followed by a short
user question.

**a)** Which PagedAttention feature makes this much cheaper than it appears?
**b)** What design guidance follows from it?

---
---

# Answer Key

## Question 1

**a)** `40 + 60 + 90 + 300 = 490` useful tokens

**b)** The batch runs until the longest finishes: `4 slots × 300 steps = 1,200` slot-steps

**c)** `490 ÷ 1,200 = 40.8%` utilization

**d)** **The 40-token request.** It finished after 40 steps but occupied its slot for all 300,
computing padding for 260 of them. Its user waited the full batch duration for the shortest answer
in the group — **the fastest request got the slowest experience.**

*Tests: LO2 — the arithmetic that motivates continuous batching.*

## Question 2

**a) No improvement — 1.00×.** Zero variance in output length means no slot ever frees early, so
there is no waste to recover.

**b) No wall-clock improvement, but utilization rises sharply.** Four requests finish by step 30
while the batch runs 430 steps, so utilization goes from ~28% to 100%. But with **no queue**, the
freed capacity has nothing to do — the 430-token request still takes 430 steps. Continuous batching
frees capacity; it does not accelerate an existing request.

**c) Substantial improvement, likely 2× or more.** Widely varying lengths mean large recoverable
waste, and a continuous arrival stream means there is always something waiting to fill a freed
slot. This is the case continuous batching was built for.

Full marks on **b** require noting the utilization/wall-clock distinction. It is the module's most
commonly missed point.

*Tests: LO2 — including the case where the honest answer is "it does nothing."*

## Question 3 — **B. The variance in output length**

Static batching wastes time when requests finish at different moments. Uniform workloads waste
nothing and gain nothing.

- **A** is the distractor. Two workloads with identical averages can have utilizations of 100% and
  17%
- **C** affects total time, not the efficiency of batching
- **D** affects prefill cost, not the decode-phase slot waste continuous batching addresses

*Tests: LO2 — the generalizing insight.*

## Question 4

**a)** `12e9 ÷ 28,672 ≈ 418,500 tokens`

**b)** `418,500 ÷ 500 ≈ 837 concurrent conversations`

**c)** Reserved per slot: `8,192 × 28,672 ≈ 235 MB`. So `12e9 ÷ 235e6 ≈ 51 slots`

**d)** **About 16×.**

Under reservation, every slot is sized for the maximum possible conversation (8,192 tokens) even
though the average conversation is 500 — so roughly 94% of every reservation is never used.
PagedAttention allocates blocks as tokens are actually generated, so a 500-token conversation
consumes about 500 tokens' worth of memory.

*Tests: LO1 — the capacity consequence, which is why the technique exists.*

## Question 5

| Sequence | Blocks | Capacity | Wasted |
|---|---|---|---|
| 33 tokens | `ceil(33/16) = 3` | 48 | **15** |
| 80 tokens | `ceil(80/16) = 5` | 80 | **0** |
| 200 tokens | `ceil(200/16) = 13` | 208 | **8** |

Total: 21 blocks, 336 tokens of capacity for 313 tokens of content — **93% efficient**.

Note that waste is bounded at **15 tokens per sequence** regardless of sequence length, which is
the property that makes paging work. Under reservation at 8,192 these three sequences would have
consumed 24,576 tokens of capacity for the same 313 tokens of content.

*Tests: LO1 — the block model applied.*

## Question 6

**a) Memory capacity.** KV cache at 100% with compute at 31% and a deep queue means the scheduler
wants to admit more sequences and cannot find blocks for them. The GPU is idle because it has
nothing more it is allowed to work on.

**b)** Three changes:

- **Reduce `max_model_len`** — frees blocks by lowering the per-sequence worst case. Costs: shorter
  maximum conversations
- **Reduce `max_num_seqs`** — makes the server queue gracefully instead of thrashing. Costs:
  nothing gained in throughput; this manages the symptom
- **Quantize the weights** — frees VRAM that becomes cache. Costs: some quality degradation, which
  must be measured
- **Rent a GPU with more VRAM.** Costs: money

**c) Quantization** (or more VRAM). The others ration existing capacity; quantization creates more
of it by shrinking the weights, which is module 4's technique arriving as a module 3 fix.

*Tests: LO4 and LO1 — reading scheduler metrics and prescribing.*

## Question 7

Model answer:

> *There are no optimal settings for both — throughput and per-request latency trade against each
> other, so a configuration tuned for the batch job's throughput will make chat responses
> noticeably slower, and vice versa. I would run two deployments with different `max_num_seqs`
> settings against the same model, or schedule the batch job for a window when chat traffic is
> low and reconfigure for it.*

Full marks require: naming the trade explicitly, and proposing a concrete resolution rather than
just identifying the problem.

*Tests: LO4 — articulating why a single answer does not exist.*

## Question 8

**a) Prefix sharing.** Identical leading tokens produce identical keys and values, so PagedAttention
lets every concurrent request point at the **same physical blocks** for the shared 800-token
prefix, with copy-on-write when they diverge. Stored once rather than once per request.

At 28 KB/token, that prefix is ~22 MB. With 100 concurrent requests, sharing saves roughly 2.2 GB.

**b) Put shared content at the front of the prompt.** The shared prefix must be a genuine
prefix — identical from token zero. Placing the system prompt and any few-shot examples first, and
the variable user content last, maximizes what can be shared. Interleaving user-specific content
early destroys the benefit.

*Tests: LO1 — a production design lever that follows from the memory model.*
