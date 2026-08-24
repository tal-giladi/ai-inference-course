# Case Study — Choosing a Serving Engine: Ollama vs. vLLM vs. SGLang

**Supplementary reading for Module 3** (and it feeds directly into Module 7's engine-choice
outcome). This is not a required lab — Module 3 already teaches vLLM in the depth this course
needs. This case study places vLLM next to the two engines it did not have room to cover, so the
choice in the capstone's decision memo is an informed one rather than a default.

---

## Why this is here

Module 3 taught you **one** serving engine — vLLM — in real depth: continuous batching, and
PagedAttention with prefix sharing. That was the right choice for a single course to go deep on.
It is not the only engine in production use, and the capstone (Module 8) asks you to *justify*
an engine choice with numbers, which is hard to do honestly if vLLM is the only engine you have
ever heard of.

Three engines, three different jobs:

| | **Ollama** | **vLLM** | **SGLang** |
|---|---|---|---|
| Built for | One local user | Many concurrent users, max throughput | Many concurrent users, structured/agentic workloads |
| Admits work via | A FIFO queue | A continuous-batching scheduler (Module 3, lesson 3.2) | A prefix-aware scheduler |
| Memory trick | None needed — one request at a time | PagedAttention (Module 3, lesson 3.3) | RadixAttention — a prefix-sharing cache |
| Typical model form | Pre-quantized GGUF (Module 4) | Full-precision or AWQ/GPTQ weights | Full-precision or quantized weights |
| Best for | Local dev, zero-setup model pulls, laptop hardware | High-traffic serving, thousands of requests | AI agents, tool loops, multi-turn chat, JSON/regex-constrained output |

The rest of this case study walks each column, connecting back to what Module 3 already gave
you.

## 1. Ollama — the local-user case Module 3 skipped on purpose

Module 3 opens by asking "fifty requests arrive at once — what do you do?" because that is the
problem vLLM solves. Ollama is what you reach for when that question does not apply: **one
person, one request at a time, on their own machine.**

Its pipeline is deliberately simple:

```
local user → FIFO queue (OpenAI-compatible API) → pre-quantized GGUF model → response
```

- **FIFO queue, not a scheduler.** Ollama does not need continuous batching (lesson 3.2) because
  there is usually nothing to batch — a single interactive user issuing one request at a time. A
  first-in-first-out queue is enough.
- **Pre-quantized GGUF, running fully on your machine.** This is the same GGUF format from Module
  4, lesson 4.4 — the CPU-friendly, `llama.cpp`-family quantization. Ollama's whole value
  proposition is `ollama pull <model>` and it just runs, no CUDA, no separate export step.
- **OpenAI-compatible API.** The same compatibility point Module 3, lesson 3.4 makes about vLLM —
  existing clients and SDKs work against it unchanged, just with a different base URL.

**Where it fits on the spectrum:** local development, prototyping a prompt or an integration
before it needs to serve anyone else, and laptop-scale hardware where there is no GPU to
schedule around. It is not designed to serve concurrent users well — there is no PagedAttention,
no continuous batching, because the problem those solve (many requests competing for one GPU)
does not exist in Ollama's target use case.

> **Connects to Module 4.** The GGUF weights you already produced in lesson 4.4 for CPU serving
> are the same artifact Ollama consumes. If your capstone scenario (Module 8) describes a single
> internal user rather than production traffic, Ollama serving your Module 4 GGUF file is a
> legitimate answer — and a much simpler one than standing up vLLM.

## 2. vLLM — what Module 3 already gave you

No new material here — this row is a summary, so the comparison table means something.

```
concurrent users → continuous batching → PagedAttention (prefix cache) → response
```

Continuous batching keeps the running batch full as requests finish (lesson 3.2). PagedAttention
allocates KV cache in fixed-size blocks on demand instead of reserving worst-case space per slot,
and — the detail worth re-reading before section 3 — **identical blocks can be shared across
requests with a common prefix** (lesson 3.3, "Prefix sharing"). vLLM already does prefix caching.
SGLang's contribution is making that the scheduler's central organizing idea, not a side effect
of the memory allocator.

**Best for:** high-traffic serving, maximizing GPU utilization, workloads measured in thousands
of requests — exactly what Module 3's concurrency sweep (lesson 3.4) demonstrated.

## 3. SGLang — pushing prefix sharing from a memory trick to a scheduling strategy

SGLang's pipeline looks structurally like vLLM's, with one piece swapped:

```
concurrent users → prefix-aware scheduler → RadixAttention cache (reuses shared prefixes) → response
```

> **RadixAttention**, in the terms Module 3 already gave you: vLLM's prefix sharing (lesson 3.3)
> reuses matching KV blocks *when a new request happens to share a prefix already in memory*. It
> is opportunistic. RadixAttention makes that the scheduler's primary structure — cached prefixes
> are organized in a radix tree (the same trie-like structure `pip` and `npm` dependency resolvers
> use for prefix lookups), so the scheduler can actively **route** a new request toward whichever
> cached prefix it matches best, and evict the least-recently-used branches when memory is tight.
> The underlying idea — identical prompt tokens produce identical keys and values, so do not
> recompute them — is exactly lesson 3.3's argument. SGLang generalizes it into the scheduler's
> main job rather than a bonus.

**Why this matters for a different traffic shape than Module 3's lab.** The concurrency sweep in
lesson 3.4 used chat requests with independent prompts and varied output lengths — a good
workload for showing off continuous batching, but each request's prefix was mostly unique. Two
workload shapes stress prefix reuse much harder than that:

- **AI agents and tool loops.** An agent re-sends its entire growing history — system prompt,
  every prior tool call and result — on every step. Nearly the whole prompt is a repeat of the
  previous request, growing by a little each time.
- **Multi-turn chat.** Each new turn resends the conversation so far. Same shape, same repeat.

For workloads like these, how well an engine reuses prefixes matters as much as how well it
batches — which is a claim you can test, not just take on faith: `assets/workload-fixture.json`
already has varied output lengths for the continuous-batching story; a fixture with **repeated,
growing prefixes** (an agent trace, or a multi-turn conversation) would exercise this column
instead, and would be a legitimate extension of the Module 5 benchmarking work if you want to
measure it yourself.

- **Structured output.** SGLang also has native support for constraining output to a JSON schema
  or a regex, useful when a downstream system parses the model's output and cannot tolerate
  malformed JSON.

**Best for:** AI agents and tool loops, multi-turn chat with long shared history, and
structured/constrained output — the columns where its scheduler earns its keep.

## 4. So which one do you actually pick?

The three columns map onto three different questions, not a ranking:

1. **Is there one user or many?** One user, local, no GPU required → Ollama. Many concurrent
   users → vLLM or SGLang.
2. **If many users, what does their traffic look like?** Independent requests at high volume,
   throughput is the goal → vLLM, exactly as Module 3 taught it. Requests that share a large,
   growing prefix — agents, tool loops, long multi-turn conversations — → SGLang, where
   RadixAttention's prefix-first scheduling pays off more than raw PagedAttention.
3. **Does a downstream system require constrained output** (a JSON schema, a regex)? That tilts
   further toward SGLang, which supports this natively.

This is the same discipline Module 3, lesson 3.4's Exercise A4 already asked of you — "which
settings would you deploy for an interactive chat product, and which for an overnight batch job"
— one level up. There, the question was *how to configure* one engine for a workload. Here it is
*which engine* fits a workload, before any configuration happens at all.

> **For the capstone (Module 8).** Your decision memo already has to justify an engine,
> quantization, and deployment target with your own measurements. If your assigned scenario
> describes agentic or multi-turn traffic, "I chose vLLM because that is what Module 3 taught"
> is not, by itself, evidence — the memo's rubric wants a reason tied to your traffic shape. This
> case study is what lets you write "I considered SGLang for its prefix-aware scheduling given
> this traffic's repeated-prefix shape, and chose vLLM anyway because \_\_\_" — or the reverse —
> instead of not knowing the alternative existed.

## Key takeaways

- Ollama, vLLM, and SGLang all speak an OpenAI-compatible API (Module 3, lesson 3.4's
  compatibility point), but they are optimized for different problems, not different points on
  the same scale
- **Ollama** targets a single local user on a GGUF model (Module 4) with a simple FIFO queue — no
  batching, no PagedAttention, because there is nothing to schedule around
- **vLLM** (Module 3) targets high-throughput concurrent serving via continuous batching and
  PagedAttention, including opportunistic prefix sharing
- **SGLang** targets the same concurrent-serving problem but organizes its scheduler around
  RadixAttention — a prefix-sharing cache structured as a radix tree — which pays off most for
  agents, tool loops, and multi-turn chat, and it adds native structured-output support
- Engine choice is a traffic-shape question, not a quality ranking — and the capstone's decision
  memo should show that reasoning, not just a default to the engine the course happened to build
  a lab around

## References

- [Ollama documentation](https://ollama.com)
- [SGLang documentation](https://docs.sglang.ai)
- [vLLM documentation](https://docs.vllm.ai) — already your primary reference from Module 3
