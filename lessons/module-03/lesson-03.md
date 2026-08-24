# Lesson 3.3 — PagedAttention

**Module 3: vLLM and Continuous Batching** · 12 minutes · CPU

---

## Introduction

Continuous batching requires admitting a request into a running batch instantly, which requires
finding it KV cache memory instantly.

This lesson is about why that was hard, how much memory the obvious approach wastes, and the
operating-systems idea that fixed it. It is the single largest efficiency gain in modern LLM
serving, and the arithmetic is simple enough to do in your head.

## The problem

Module 1 gave you the formula: the KV cache grows by a fixed amount per token. For our model,
about 28 KB per token.

A server does not know how long a response will be. The user asks a question; the answer might be
five tokens or five hundred. So the naive approach is to reserve enough for the worst case, per
request slot.

Do the damage arithmetic:

> **📐 The cost of reservation**
>
> ```
> max_model_len                   = 4,096 tokens
> KV per token (Qwen2.5-1.5B)     ≈ 28 KB
>
> reserved per slot               = 4,096 × 28 KB  ≈ 112 MB
> typical actual use (300 tokens) =   300 × 28 KB  ≈ 8.4 MB
>
> waste per slot                  ≈ 93%
> ```

Ninety-three percent.

Put it in terms that matter operationally. Suppose you have enough free memory for 100 slots'
worth of reserved cache. You can serve **100 conversations** — but they are using, on average,
about 7% of what you set aside for them. The memory to serve 1,400 conversations is sitting there,
allocated, untouched, because it was promised to sequences that will never grow long enough to use
it.

That is the constraint that made LLM serving expensive before this was solved. And it interacts
badly with continuous batching: fewer slots means less scope for the scheduler to keep the batch
full.

## The operating-system idea

Operating systems solved this problem decades ago for program memory.

A program does not receive one contiguous block sized for its maximum possible appetite. It
receives fixed-size **pages**, which need not be next to each other in physical memory. A page
table maps the program's tidy sequential view onto pages scattered anywhere. Nothing is reserved
for what the program *might* use — pages arrive when needed.

Apply that to the KV cache:

> **PagedAttention** stores the KV cache in fixed-size **blocks**, each holding a small number of
> tokens. Each sequence has a **block table** mapping its logical token positions onto physical
> blocks located anywhere in memory. A new block is allocated only when the current one fills.

## What this buys

**Reservation disappears.** A 300-token conversation occupies about 300 tokens' worth of blocks.
Not 4,096.

**Internal waste is bounded and small.** The only waste is the partly-filled last block of each
sequence — at most one block's worth, regardless of how short the sequence is or how long the
maximum is. With a block size of 16 tokens, that is at most 15 tokens of waste per sequence, or
about 420 KB. Compare to 104 MB under reservation.

**External fragmentation disappears.** All blocks are the same size, so any free block fits any
sequence. There is no situation where you have enough total free memory but cannot use it because
it is in the wrong-sized pieces.

**Blocks can be shared.** This one deserves its own section.

## Prefix sharing

Two requests that begin with the same tokens produce the same keys and values for those tokens.
Identical content, identical computation, identical result.

So they can point at the **same physical blocks**, and diverge only when their content diverges —
at which point the block being written gets copied first, so neither corrupts the other. This is
copy-on-write, the same mechanism operating systems use when a process forks.

Why this matters in practice:

- **A shared system prompt.** Every request in your application starts with the same 500-token
  instruction block. Under sharing, that is stored **once** for all concurrent requests, not once
  per request
- **Few-shot examples.** Same argument, often much longer
- **Multiple samples from one prompt.** Generating five candidate answers to the same question
  shares the entire prompt

Serving many requests that share a long prefix is therefore far cheaper than a naive memory
calculation suggests. This is a real production lever, and it is worth designing for — putting the
shared instructions at the *front* of the prompt so the common prefix is as long as possible.

> **Beyond this course.** vLLM's prefix sharing is opportunistic — it reuses a matching prefix
> when one happens to be in memory. Some engines (SGLang, notably) build their entire scheduler
> around this idea instead, using a prefix-sharing cache called RadixAttention to actively route
> requests toward cached prefixes rather than reuse them by chance. That is most valuable for
> traffic this course's lab does not generate — AI agents and multi-turn chat, where most of each
> new request repeats the previous one. See `assets/case-study-serving-engine-landscape.md` if you
> want to see where vLLM sits next to that engine, and Ollama, on a wider map.

> **A note on scope**
>
> This lesson does not cover how the attention computation reads keys and values scattered across
> non-contiguous blocks. That is a kernel implementation detail. What you need is the memory
> model, and you now have it.

## A worked layout

Block size: 16 tokens. Three sequences of 35, 8, and 100 tokens.

```
sequence A   35 tokens  →  3 blocks  (48 token capacity, 13 wasted)
sequence B    8 tokens  →  1 block   (16 token capacity,  8 wasted)
sequence C  100 tokens  →  7 blocks  (112 token capacity, 12 wasted)

total: 11 blocks = 176 tokens of capacity
       for 143 tokens of content
       → 81% efficient
```

Now the same three sequences under reservation at `max_model_len = 4,096`:

```
3 slots × 4,096 tokens = 12,288 tokens reserved
       for 143 tokens of content
       → 1.2% efficient
```

**81% versus 1.2%.** Those two numbers sitting side by side are the lesson.

### With sharing

Suppose sequences A and B both begin with the same 200-token system prompt.

Under paging without sharing, that prefix costs 13 blocks each — 26 blocks total. Under sharing,
both block tables point at the **same 13 blocks**, and each sequence allocates its own blocks only
where the content differs. Thirteen blocks saved out of 26 for the shared portion, and the saving
grows linearly with the number of concurrent requests using that prompt.

## Practice

### 1. Block arithmetic

Block size 16. How many blocks does each sequence need, and how many tokens are wasted?

- 10 tokens
- 47 tokens
- 130 tokens

<details>
<summary>Answers</summary>

- **10 tokens** → 1 block (capacity 16), **6 wasted**
- **47 tokens** → 3 blocks (capacity 48), **1 wasted**
- **130 tokens** → 9 blocks (capacity 144), **14 wasted**

Total waste across all three: 21 tokens ≈ 588 KB. Under reservation at 4,096, the same three
sequences would have reserved 12,288 tokens ≈ 336 MB.
</details>

### 2. Capacity planning

A GPU has **8 GB free** after loading weights. KV cache is **28 KB per token**. Average
conversation length is **400 tokens**.

- a) How many total tokens of cache fit?
- b) How many concurrent conversations is that, under paging?
- c) How many under 4,096-token reservation?

<details>
<summary>Answers</summary>

**a)** `8 GB ÷ 28 KB ≈ 285,000 tokens`

**b)** `285,000 ÷ 400 ≈ 713 concurrent conversations`

**c)** Each slot reserves `4,096 × 28 KB ≈ 112 MB`, so `8 GB ÷ 112 MB ≈ 71 slots`

**713 versus 71.** A tenfold difference in how many users one GPU serves, from a memory management
decision — no change to the model, the hardware, or the arithmetic being performed.

This is why the technique matters, and it connects directly back to lesson 3.2: ten times the
concurrent capacity is ten times the scope for the scheduler to keep the batch full.
</details>

### 3. Judgment: why not block size 1?

If smaller blocks mean less waste, would a block size of **1 token** be ideal? Waste would be
zero.

<details>
<summary>Answer</summary>

No — and this is a good instinct that runs into real costs.

Smaller blocks mean **more blocks**, which means larger block tables to store and more indirection
to follow on every attention step. The bookkeeping overhead grows as the waste shrinks, and past a
point you spend more on managing memory than you save by managing it precisely.

Real implementations use 16 or 32 tokens per block as a balance. The waste at that size is already
small enough — at most 15 or 31 tokens per sequence — that further reduction is not worth the
overhead.
</details>

## Key takeaways

- Reserving maximum-length KV cache per slot wastes roughly **93%** of it
- **PagedAttention** stores cache in fixed-size blocks with per-sequence block tables, allocated on
  demand
- Waste falls to at most one partial block per sequence
- All blocks are the same size, so external fragmentation disappears
- Identical blocks can be **shared** across requests, making common prefixes nearly free
- In our worked example, paging served **713 concurrent conversations** where reservation served
  **71**
- More cache capacity means more scope for continuous batching to keep the batch full

## What's next

Both ideas are now clear. Time to start the server that implements them, drive it with concurrent
clients, and watch throughput and latency move in opposite directions on your own machine.
