# Setup Guide

**Complete this before module 1.** It takes 15–30 minutes, most of which is a download running in
the background. Doing it during class time means watching a progress bar instead of learning.

---

## What you need

- **Python 3.10 or newer**
- **Docker Desktop** (Windows, macOS) or **Docker Engine** (Linux) — needed from module 3
- **~20 GB of free disk** — the model, its ONNX export, quantized variants, and container images
- **8 GB of RAM minimum**, 16 GB comfortable
- Windows, macOS (Intel or Apple Silicon), or Linux
- **A Google account** — for the free Colab GPU used in modules 3, 6, and 8
- **A Hugging Face account** — free to create; you add a payment method before module 6

> **No GPU of your own is required at any point in this course.** GPU work runs on free Colab and on
> a Hugging Face Inference Endpoint. Total spend across all eight modules is **$3–8**.

`assets/lab-environments.md` covers all four environments in detail — setup, and how to stop each
one costing you anything. Read it before module 3.

---

## 1. Python and the virtual environment

Check your version:

```bash
python --version    # or python3 --version
```

If it is below 3.10, install a newer one from python.org or your package manager.

Create and activate the environment:

```bash
# macOS / Linux
python3 -m venv venv
source venv/bin/activate

# Windows PowerShell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

Your prompt should now show `(venv)`. **Activate this environment every time you work on the
course** — a missing activation is the most common cause of "the package is installed but Python
cannot find it."

---

## 2. Install the packages

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

`requirements.txt`:

```
# Core — modules 1 and 2
torch>=2.1.0
transformers>=4.44.0
accelerate>=0.30.0
sentencepiece
protobuf

# Module 2 — ONNX export and runtime
optimum[onnxruntime]>=1.20.0
onnx>=1.16.0
onnxruntime>=1.18.0

# Modules 3, 6, 7, 8 — client only.
# vLLM itself runs in a container (module 3) or on Colab (module 6),
# NOT installed locally -- its CPU build is fragile across platforms.
openai>=1.30.0
huggingface_hub>=0.23.0

# Module 5 — benchmarking and charts
matplotlib
numpy
```

> **⚠️ Version pinning**
>
> The versions above are minimums, tested as of the course's publication date. The ONNX toolchain
> (module 2) and the quantization tooling (module 4) are the two fastest-moving parts of this
> stack.
>
> If a command in a lesson fails with an error the lesson does not describe, **check your versions
> before debugging anything else.** Each affected lesson names a fallback.

### Platform notes

**Apple Silicon** — `torch` installs with Metal support automatically. Module 2's CoreML execution
provider needs `onnxruntime-silicon` rather than `onnxruntime`; lesson 2.2 explains why you should
measure it against plain CPU rather than assuming it is faster.

**Windows** — no special notes for the Python packages. Docker Desktop needs WSL 2, which its
installer sets up; allow it to when prompted.

**Linux** — no special notes.

---

## 3. Download the model

This is ~3 GB. **Start it now and read the rest of this page while it runs.**

```bash
python -c "
from huggingface_hub import snapshot_download
snapshot_download('Qwen/Qwen2.5-1.5B-Instruct')
print('Download complete.')
"
```

---

## 4. Verify

Run this. It confirms the packages work, the model loads, and — importantly — it prints the config
values that **lesson 1.2 asks you to read for yourself**.

```python
"""Setup verification for LLM Inference and Deployment."""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"

print(f"torch {torch.__version__}")

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, torch_dtype=torch.float16, device_map="cpu"
)

cfg = model.config
params = sum(p.numel() for p in model.parameters())

print("\n--- Values you need for lesson 1.2 ---")
print(f"  parameters           {params:,}  ({params / 1e9:.2f} B)")
print(f"  num_hidden_layers    {cfg.num_hidden_layers}")
print(f"  num_attention_heads  {cfg.num_attention_heads}")
print(f"  num_key_value_heads  {cfg.num_key_value_heads}")
head_dim = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
print(f"  head_dim             {head_dim}")

kv_per_token = 2 * cfg.num_hidden_layers * cfg.num_key_value_heads * head_dim * 2
print(f"\n  KV cache per token   {kv_per_token:,} bytes ({kv_per_token / 1024:.0f} KB)")
print(f"  weights (FP16)       {params * 2 / 1e9:.2f} GB")

print("\n--- Generating ---")
inputs = tokenizer("The capital of France is", return_tensors="pt")
out = model.generate(**inputs, max_new_tokens=10, do_sample=False)
print(f"  {tokenizer.decode(out[0], skip_special_tokens=True)}")

print("\nSetup complete.")
```

You should see the config values, a KV-cache-per-token figure of roughly 28 KB, a weight size of
roughly 3.08 GB, and a sensible completion.

> **If your config values differ from the lesson's**, trust yours — the model card may have
> changed. Recompute the lesson's arithmetic with your numbers. Reading values from `config.json`
> rather than accepting them from a slide is the habit lesson 1.2 is trying to build.

---

## 5. Find your memory bandwidth

Lesson 1.2 asks you to calculate a decode speed ceiling, which needs this number.

| Your hardware | Approximate bandwidth |
|---|---|
| Apple M1 | ~68 GB/s |
| Apple M1 Pro / Max | ~200 / ~400 GB/s |
| Apple M2 / M3 | ~100 GB/s |
| Apple M2 Pro / Max | ~200 / ~400 GB/s |
| DDR4-3200, dual channel | ~51 GB/s |
| DDR5-4800, dual channel | ~77 GB/s |
| DDR5-5600, dual channel | ~89 GB/s |
| **Cannot determine** | **use 50 GB/s** |

To find your memory type:

```bash
# Windows
wmic memorychip get Speed,MemoryType

# macOS
system_profiler SPHardwareDataType | grep -i memory

# Linux
sudo dmidecode -t memory | grep -i speed
```

Write the number down. You will use it in every module.

---

## 6. Find your physical core count

Module 2's thread sweep needs the **physical** core count, which is not what most tools report.

```bash
# Windows PowerShell
Get-CimInstance Win32_Processor | Select-Object NumberOfCores, NumberOfLogicalProcessors

# macOS
sysctl -n hw.physicalcpu

# Linux
lscpu -p=Core,Socket | grep -v '^#' | sort -u | wc -l
```

---

## 7. Install and configure Docker

Needed from module 3 onward. Install **Docker Desktop** (Windows, macOS) or **Docker Engine**
(Linux) from docker.com, then verify:

```bash
docker --version
docker run --rm hello-world
```

**Allocate enough memory.** Docker Desktop's default limit is too small for a 1.5B model:

> **Docker Desktop → Settings → Resources → Memory: at least 8 GB**

On Linux the container uses host memory directly, so no configuration is needed.

You do not need to pull any images now — module 3 does that.

---

## 8. Create your results file

Create `results.md` in your working directory:

```markdown
# Inference Results

**Machine:** [processor], [n] physical cores, [x] GB RAM
**Memory bandwidth:** [y] GB/s
**Model:** Qwen2.5-1.5B-Instruct
**Calculated FP16 decode ceiling:** [y GB/s ÷ 3.08 GB] tokens/sec

| Variant | Hardware | Prompt | Output | TTFT (s) | TPOT (s) | tok/s | Notes |
|---------|----------|--------|--------|----------|----------|-------|-------|
```

> **Keep this file for the whole course.** Every module adds rows, and it is a capstone
> deliverable. Reconstructing it later means redoing labs — and from module 6 onward, re-renting
> GPUs.

---

## Checklist

- [ ] Python 3.10+ installed
- [ ] Virtual environment created and activated
- [ ] Packages installed
- [ ] Model downloaded (~3 GB)
- [ ] Verification script ran and generated text
- [ ] Config values recorded
- [ ] Memory bandwidth recorded
- [ ] Physical core count recorded
- [ ] Docker installed, `hello-world` runs, memory set to 8 GB+
- [ ] Google account ready (for Colab, from module 3)
- [ ] Hugging Face account ready (payment method needed before module 6)
- [ ] `results.md` created

You are ready for module 1.
