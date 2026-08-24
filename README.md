# LLM Inference and Deployment

**8 modules · 33 lessons · 8 quizzes · 1 capstone · 3 case studies · ~65,500 words · ~6.5 hours of instruction**

Getting a language model to answer a question on your laptop is easy. Getting it to answer thousands of questions per minute, fast enough that users don't leave, cheaply enough that finance doesn't complain, and reliably enough that it doesn't wake you at 3am — that is a different job. This course is about that job.

Built end to end from [`brief/course-brief.md`](brief/course-brief.md). One small open-weights model is carried through all eight modules: run it, take it apart, export it, shrink it, serve it, measure it under load, containerize it, and deploy it to a rented GPU and a production cloud.

---

## Start Here

| If you are… | Read |
|---|---|
| Deciding whether to run this course | [`output/course-summary.md`](output/course-summary.md) |
| Assessing curriculum quality | [`output/review-notes.md`](output/review-notes.md) |
| Teaching it | [`output/instructor-guide.md`](output/instructor-guide.md), then [`curriculum/course-outline.md`](curriculum/course-outline.md) |
| Taking it | [`assets/setup-guide.md`](assets/setup-guide.md), then [`lessons/module-01/lesson-01.md`](lessons/module-01/lesson-01.md) |
| Reading the whole thing in one file | [`output/course/llm-inference-and-deployment.md`](output/course/llm-inference-and-deployment.md) |

Use the sidebar to browse module by module, or jump straight to a lesson.

---

## Who It's For

AI engineers and developers who already *use* LLMs through an API and now need to *run* them. No GPU needed for the first five modules, no CUDA experience, and no model training background — this course is entirely about inference. ONNX, vLLM, and quantization are each introduced from zero.

---

## Contents

### Curriculum — `curriculum/`
- `course-outline.md` — audience, outcomes, module map, design rationale
- `module-01-plan.md` … `module-08-plan.md` — lesson plans with objectives and design rationale

### Lessons — `lessons/module-NN/lesson-NN.md`

| Module | Lessons | Title |
|---|---|---|
| 01 | 4 | Inference Fundamentals and Metrics |
| 02 | 4 | ONNX Runtime |
| 03 | 4 | vLLM and Continuous Batching |
| 04 | 4 | Quantization |
| 05 | 4 | Benchmarking and Performance Tuning |
| 06 | 4 | Containerized Local Serving |
| 07 | 4 | Hosted and Rented GPU Deployment |
| 08 | 5 | Cloud Deployment and Capstone |

Every module ends with a hands-on lab, run on the same model carried across all eight modules.

### Assessments — `assessments/`
- `module-NN-quiz.md` — per-module quiz with answer key
- `capstone-project.md` — final deployment project brief

### Assets — `assets/`
- `setup-guide.md` — environment setup
- `lab-environments.md` — the four lab environments: setup, GPU verification, pausing endpoints, cost control
- `eval-prompts.json` / `score_eval.py` — Module 4 quality evaluation set (30 prompts, three categories) and scoring script
- `workload-fixture.json` — 50-request workload used in the Module 3, 5, 7, and 8 concurrency sweeps
- Three supplementary case studies: serving engine landscape (Ollama vs. vLLM vs. SGLang), a real GGUF deployment OOM, and a fine-tuning attempt that lost to few-shot prompting

---

## Status

Content complete and internally consistent. **Before first delivery**, four items need a technical run-through — see the pre-delivery checklist at the end of [`output/review-notes.md`](output/review-notes.md).

> The single-file compilation includes quiz answer keys inline. If students shouldn't see them, split the quizzes out — the source files in `assessments/` have a clear `# Answer Key` divider partway through each.
