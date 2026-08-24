# Case Study — When Fine-Tuning Breaks: Catastrophic Forgetting and the Few-Shot Alternative

**Supplementary reading for Module 8, lesson 8.5** ("What this course deliberately left out"). This
course is entirely about inference — running a model that already exists. Training and fine-tuning
are named there as a deliberate boundary, not an oversight. This case study is why that boundary is
worth respecting until you have the data to justify crossing it.

---

## Why this is here

Lesson 8.5 points at fine-tuning as a natural next question and suggests starting with LoRA. It does
not show what happens when fine-tuning is attempted with too little data, because that is a training
problem, not an inference one — outside this course's scope.

It is included here anyway because the failure mode is common, the fix that worked did not involve
training at all, and two of the underlying mechanics — memory-efficient loading and precision — are
things this course already taught you, applied to a different problem.

## 1. The starting problem: junk output

An engineer fine-tuned an instruction-tuned 8-billion-parameter model (the "Qwen 8B" family) on a
custom dataset of **10 rows**, hoping to adjust its tone and format for a narrow task.

**Symptom:** the fine-tuned model produced nonsensical output — stray mathematical symbols
(`\frac`, `\times`, `\textcup`) and repetitive strings — instead of coherent sentences.

**Cause: catastrophic forgetting.**

> **Catastrophic forgetting** is what happens when fine-tuning on a very small, narrow dataset lets
> gradient descent overwrite the general-purpose knowledge already encoded in the model's weights,
> in order to fit the few examples it was shown. The model does not learn the narrow task *in
> addition to* everything else it knew — it partially unlearns everything else, because ten rows of
> gradient signal is a large, repeated push in one direction with nothing to counterbalance it.

A large pretrained model's weights encode general language ability across an enormous amount of
prior training. Ten rows of fine-tuning data, run over enough steps to have any effect, is a strong
and narrow signal relative to that — strong enough to distort the weights without providing enough
breadth to relearn general coherence around the change.

## 2. What was tried, and why each attempt fell short

| Strategy | Goal | Result | Why |
|---|---|---|---|
| **Lower the learning rate** | Slow down how fast weights change | Improved, but still incoherent | Even at a very small learning rate (`5e-6`), 10 rows do not provide enough signal to stabilize training — a smaller step in the wrong direction is still the wrong direction |
| **Lower the LoRA rank** (`r=4`) | Update fewer parameters | More stable, but poor quality | A lower rank limits how much the model's behavior *can* change, which reduces collapse — but it does not fix the underlying lack of data, so quality suffers instead |
| **Disable `<think>` template blocks** | Remove a source of template confusion | Better formatting, same core problem | The base model's chat template reserves space for a "thinking" step. Without enough examples to teach the model how to fill or skip that space, it got stuck looping inside it |
| **Force a single-GPU `device_map`** | Fix an out-of-memory crash | **This one worked** | See below |

**On the `device_map` fix specifically:** the 8B model needs roughly 5.5 GB of VRAM in 4-bit
precision — comfortably small. But PyTorch's automatic device mapping (`device_map="auto"`) was
splitting the model unpredictably across CPU and GPU, which produced an out-of-memory crash despite
the model easily fitting on a single GPU on its own. Pinning it explicitly to one device —
`device_map={"": 0}` — removed the ambiguity and let the load succeed. This did not fix the
catastrophic-forgetting problem; it fixed a separate, earlier crash that was blocking any training
run at all.

None of the first three rows fixed the actual problem. They made a broken approach slightly less
broken. That is the tell that the approach itself — fine-tuning on 10 rows — was the wrong tool, not
that it needed one more adjustment.

## 3. The fix that actually worked: few-shot prompting

Instead of permanently changing the model's weights (fine-tuning), the working solution supplied the
same 2–3 high-quality examples **inside the prompt, at request time** — a technique called few-shot
prompting.

**Why it worked, and why that is not a coincidence:**

- **Zero risk of collapse.** The base weights never change, so there is nothing to catastrophically
  forget.
- **In-context learning.** Large language models are demonstrably good at inferring a task's tone
  and format from a small number of examples shown in the prompt itself, without any weight update.
- **No training overhead.** No gradient computation, no training infrastructure, no risk of a bad
  run damaging a checkpoint you have to discard.

This is the same trade-off Module 4's post-training-quantization-versus-QAT discussion makes from a
different angle (lesson 4.3): the heavier, training-based approach is not automatically the better
one. Here, the lighter, inference-time approach was not just cheaper — it was the one that actually
worked, because the dataset was too small to support the heavier approach at all.

## 4. Lessons worth carrying forward

- **Dataset size is not a detail — it decides whether fine-tuning is viable at all.** As a rough
  rule of thumb, stable fine-tuning wants somewhere in the range of **500–1,000** diverse examples.
  Below roughly 100, few-shot prompting is usually the better tool, not a fallback.
- **Padding direction matters, and it is different in the two directions you'd expect.** Use
  `padding_side='right'` during training and `padding_side='left'` during generation. This is not
  arbitrary: during training, the loss on padding positions is masked out, so right-padding does not
  disturb it. During generation with a decoder-only model, the *next* token is always predicted from
  the *last* position in the sequence — left-padding keeps the real content anchored at the end, so
  the model is always predicting from real tokens rather than from padding.
- **4-bit quantized loading (`BitsAndBytesConfig`) is a training-time memory tool, not the same
  thing as Module 4's quantization.** It exists to let a model *fit in memory to be fine-tuned* on
  consumer or free-tier GPUs (this is the mechanism behind QLoRA). Module 4's GPTQ, AWQ, and GGUF
  workflows quantize an already-trained model to make **inference** smaller and faster. Same
  underlying idea — fewer bits per weight — applied to solve two different problems at two different
  points in a model's life.

## How this connects back to the course

- **The scope boundary in lesson 8.5 is not arbitrary.** Fine-tuning is a legitimately different
  discipline with its own failure modes, its own data requirements, and its own debugging process —
  this case study is one example of that process, and none of it looks like the inference work this
  course teaches.
- **Before reaching for fine-tuning on a new problem, ask whether few-shot prompting solves it
  first.** It is cheaper, safer, and — with a small dataset — frequently more effective, not just
  more convenient.
- **Quantization is one idea used for two different jobs.** Recognizing which job you are doing
  (fit a model to train it, versus shrink a finished model to serve it) determines which tool
  (`BitsAndBytesConfig` versus GPTQ/AWQ/GGUF) is the right one to reach for.
