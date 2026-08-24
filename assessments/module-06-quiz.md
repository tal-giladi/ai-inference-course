# Module 6 Quiz — Containerized Local Serving

**7 questions · ~20 minutes · Open notes**

---

## Question 1 — Practical

Find the problems in this Dockerfile. For each, state the cost.

```dockerfile
FROM nvidia/cuda:12.1.0-devel-ubuntu22.04

WORKDIR /app
COPY . .

RUN apt-get update && apt-get install -y python3.10 python3-pip
RUN pip3 install -r requirements.txt

ARG HF_TOKEN
RUN echo $HF_TOKEN > /root/.cache/huggingface/token

CMD ["python3", "server.py"]
```

---

## Question 2 — Diagnosis

Your container is running on a rented A10G instance. It starts cleanly, answers requests correctly,
and produces **4 tokens/sec**.

**a)** What is almost certainly wrong?
**b)** List, in order, the four things you would check.
**c)** Why did nothing in the logs indicate a problem?

---

## Question 3 — Scenario

Choose a weight-loading strategy for each and justify in one sentence.

**a)** A serverless endpoint with scale-to-zero, receiving traffic in unpredictable bursts.
**b)** A development setup where you are testing four different quantization levels of the same
model on one machine.
**c)** A production endpoint serving one fixed model, running continuously.

---

## Question 4 — Short answer

A team deploys a new version of their inference service using a rolling update. The orchestrator
starts the new container, sees the HTTP port respond, marks it healthy, and terminates the old
container.

The service is completely unavailable for four minutes.

**a)** What went wrong?
**b)** What specifically should they change?
**c)** Why did this not happen in their staging environment, which uses a much smaller model?

---

## Question 5 — Calculation

You need to serve a model with these properties on a rented GPU:

```
parameters          3 B, FP16
num_hidden_layers   32
num_key_value_heads 4
head_dim            128
max_model_len       8,192
max_num_seqs        24
```

**a)** Compute the total VRAM requirement including 2 GB of headroom.
**b)** Which is the smallest suitable tier: 16 GB, 24 GB, or 40 GB?
**c)** If only the 16 GB tier were available, name two settings you could change and the cost of
each.

---

## Question 6 — Multiple choice

Why does a warmup inference belong in the readiness check rather than being skipped to save
startup time?

- **A.** It reduces the model's memory footprint
- **B.** It pays lazy initialization costs before real traffic arrives, and verifies the model can
  actually produce a token on the expected device
- **C.** It is required by most orchestrators
- **D.** It improves the model's output quality

---

## Question 7 — Cost reasoning

You rent a GPU at **$0.65/hour** for a lab session.

**a)** You work for 90 minutes and destroy the instance. Cost?
**b)** You stop the instance instead of destroying it, and the attached 100 GB volume bills at
$0.10/GB/month. What does a month of that cost?
**c)** State the operational rule in one sentence.

---
---

# Answer Key

## Question 1

**Four problems:**

1. **`devel` base image.** Nothing compiles CUDA code here. Costs several gigabytes of image size,
   which becomes cold-start pull latency in module 7. Use `runtime`

2. **`COPY . .` before the dependency install.** Any file change invalidates both the apt and pip
   layers. Costs minutes on every rebuild. Copy `requirements.txt` first, install, then copy code.
   Also: with no `.dockerignore`, the entire build context — potentially including gigabytes of
   model weights — is uploaded to the daemon on every build

3. **Package caches retained.** No `--no-install-recommends`, no `rm -rf /var/lib/apt/lists/*` in
   the same layer, no `--no-cache-dir` on pip. Costs hundreds of megabytes of permanent dead weight

4. **The token is baked into a layer.** This is the serious one. **A secret written into a layer is
   in the image permanently** and recoverable by anyone who pulls it — deleting it in a later layer
   does not remove it. Inject tokens at runtime with `-e HF_TOKEN`, never at build time

Full marks require identifying the token as a security problem distinct from the efficiency
problems.

*Tests: LO1 — including the non-recoverable mistake.*

## Question 2

**a) It is running on CPU.** An A10G serving a small model should produce hundreds of tokens per
second. Four tok/s is laptop territory.

**b) In order:**

1. `torch.cuda.is_available()` **inside the container** — fastest and most definitive
2. Was `--gpus all` actually passed to `docker run`?
3. `nvidia-smi` inside the container — is the device visible at all?
4. Is the container toolkit installed on the host, and is the container's CUDA version compatible
   with the host driver?

**c) Because CPU fallback is not an error.** The framework found no GPU, used the CPU, and produced
correct results. Nothing failed. The only symptom is speed, which is why a throughput number wildly
below what the hardware should deliver must be treated as a signal rather than an acceptable
result.

*Tests: LO2 — the silent failure and the diagnostic order.*

## Question 3

**a) Bake the weights into the image.** Every cold start pays the image pull, so you want that pull
to be the only cost — not a pull followed by a multi-gigabyte download. Keep the image otherwise
minimal.

**b) Mount as a volume.** Four variants on one machine you control: mounting lets you swap models
without rebuilding, and all four share one host directory. Baking would mean four large images.

**c) Bake, or download-once.** Cold starts are rare for a continuously running server, so the
cold-start cost barely matters. The deciding factor is operational preference: baking gives one
immutable artifact that is easy to roll back; downloading allows model updates without a rebuild.
Either is defensible.

*Tests: LO1 — the strategy trade-off applied to distinct situations.*

## Question 4

**a) They conflated liveness with readiness.** The HTTP port opened seconds after container start,
but the model needed four more minutes to load into VRAM. The orchestrator saw an open port,
concluded the new version was healthy, and killed the only working instance.

**b)** Implement a **separate readiness endpoint** that returns 503 until the model is fully loaded
and has completed a warmup inference, and configure the orchestrator to gate traffic and rolling
updates on **readiness**, not liveness. Also increase the health check grace period to exceed the
measured load time.

**c) Because staging used a small model that loaded in a few seconds.** The gap between "port open"
and "model ready" was small enough to be invisible. The bug was always present; the small model
hid it.

This is worth noting generally: **staging environments that differ in scale hide exactly the timing
bugs that matter in production.**

*Tests: LO3 — the failure mode and why it escapes testing.*

## Question 5

**a)**
```
weights     3e9 × 2 = 6.0 GB
KV/token    2 × 32 × 4 × 128 × 2 = 65,536 bytes = 64 KB
KV total    64 KB × 8,192 × 24 ≈ 12.6 GB
headroom    2.0 GB
                     ────────
total              ≈ 20.6 GB
```

**b) The 24 GB tier.** 16 GB is insufficient; 40 GB is wasteful.

**c)** Two options for a 16 GB card (need to save ~4.6 GB):

- **Reduce `max_num_seqs` to 16.** KV drops to ~8.4 GB, total ~16.4 GB — still marginal, so 14
  sequences. Costs: about 40% less concurrent capacity
- **Reduce `max_model_len` to 4,096.** KV halves to ~6.3 GB, total ~14.3 GB. Fits comfortably.
  Costs: conversations are capped at half the length
- **Quantize to INT8.** Weights drop to 3 GB, total ~17.6 GB — still slightly over, so combine with
  one of the above. Costs: measurable quality change

Note that the KV cache dominates here (12.6 GB versus 6 GB of weights), so **the settings that
control cache are the effective levers** — quantization alone does not solve it. Full marks for
noticing this.

*Tests: LO4 — instance sizing, and recognizing which term dominates.*

## Question 6 — **B**

The warmup pays lazy initialization — kernel compilation, buffer allocation — before a real user
would have to, and it **proves the model can actually produce a token on the device you think it is
on**. That second property catches the silent CPU fallback from question 2 before any traffic
arrives.

- **A** is false
- **C** is false — it is a design choice, not a requirement
- **D** is false; warmup does not affect output quality

*Tests: LO3 — why the check earns its seconds.*

## Question 7

**a)** `1.5 hours × $0.65 = $0.98`

**b)** `100 GB × $0.10 = $10.00/month` — for a machine doing nothing.

**c)** **Destroy instances rather than stopping them; stopped instances still bill for attached
storage, and you are charged for existence rather than use.**

Credit for noting that $10/month is small individually but that this is exactly how forgotten
resources accumulate — and that the instance itself, if left running rather than stopped, would be
$468/month.

*Tests: LO4 — the cost discipline the module enforces.*
