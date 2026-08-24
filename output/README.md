# Compiled Course Output

**LLM Inference and Deployment** — compiled 2026-08-21, updated 2026-08-23 (added three supplementary
case studies)

## What is here

### `course/` — student-facing package

| File | Contents |
|---|---|
| `llm-inference-and-deployment.md` | The complete course in one document: setup guide, 33 lessons, 8 quizzes with answer keys, capstone brief, and 3 supplementary case studies. ~65,500 words |
| `lab-environments.md` | The four lab environments: setup, GPU verification, pausing endpoints, cost control |
| `case-study-gguf-endpoint.md` | Supplementary (Module 7): deploying a 27B GGUF model to a Hugging Face Inference Endpoint via the built-in `llama.cpp` engine, including a real OOM failure and its diagnosis. Also embedded in the single-file compilation |
| `case-study-finetuning-vs-fewshot.md` | Supplementary (Module 8, lesson 8.5): a real fine-tuning attempt that collapsed from catastrophic forgetting on 10 rows of data, and why few-shot prompting won. Also embedded in the single-file compilation |
| `case-study-serving-engine-landscape.md` | Supplementary (Module 3): places vLLM next to Ollama (single-user, FIFO, GGUF) and SGLang (RadixAttention prefix-aware scheduling for agents and multi-turn chat) — feeds the capstone's engine-choice justification. Also embedded in the single-file compilation |
| `eval-prompts.json` | Module 4 quality evaluation set — 30 prompts, three categories |
| `score_eval.py` | Scoring script for the evaluation set |
| `workload-fixture.json` | 50-request workload for the modules 3, 5, 7, and 8 concurrency sweeps |

> **Before distributing:** the single-file compilation includes answer keys inline. If students
> should not see them, split the quizzes out — the source files in `assessments/` have a clear
> `# Answer Key` divider partway through each.

### `instructor/` — delivery and maintenance package

| File | Contents |
|---|---|
| `instructor-guide.md` | Per-module teaching notes, common misconceptions, capstone grading, maintenance schedule, compression options |
| `review-notes.md` | Phase 5 review: defects found and fixed, consistency verification, open issues, pre-delivery checklist |
| `course-outline.md` | Full course design: outcomes, module map, objective coverage |
| `module-01-plan.md` … `module-08-plan.md` | Per-module lesson plans with design rationale and open items |

### Top level

- `course-summary.md` — one-page overview of the whole course

## Source layout

```
brief/        course brief
curriculum/   outline + 8 module plans
lessons/      33 lessons in 8 module directories
assessments/  8 quizzes + capstone
assets/       setup guide, fixtures, scoring script, 3 case studies
output/       this compiled package
```

## Status

Content complete and internally consistent. **Four items require a technical run-through before
first delivery** — see the pre-delivery checklist at the end of `instructor/review-notes.md`.
