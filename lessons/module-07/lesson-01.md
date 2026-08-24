# Lesson 7.1 — Who Manages What

**Module 7: Hosted and Rented GPU Deployment** · 10 minutes · Hugging Face

---

## Introduction

Module 6 built your container locally and measured what the model does on a real GPU. You still own
every decision: the image, the engine, the weights, the readiness check.

There are other people willing to do some of that. This lesson is about what they do, what they
charge, and how to decide — framed as a spectrum rather than a product list, so the framework
survives the products changing.

> **💰 Module 7 total: roughly $3–8.** This module creates more billable resources than any other,
> including one kind that looks idle while billing. The teardown checklist in lesson 7.4 is
> required.

## The spectrum of responsibility

| You manage | Self-hosted GPU (module 6) | Rented pod | Managed endpoint | Commercial API |
|---|---|---|---|---|
| Hardware | ✓ | ✗ | ✗ | ✗ |
| OS and drivers | ✓ | mostly | ✗ | ✗ |
| Container | ✓ | ✓ | ✓ | ✗ |
| Serving engine | ✓ | ✓ | sometimes | ✗ |
| Scaling | ✓ | ✓ | ✗ | ✗ |
| Model choice | ✓ | ✓ | ✓ | ✗ |

Read left to right: **you give up control and gain time.**

Now look at the bottom row. **Model choice survives almost the whole way across.** You can run your
own quantized fine-tune on a fully managed endpoint. It only disappears at the commercial API.

That is the real dividing line — not "managed versus self-hosted" but **"hosting a model" versus
"buying tokens."** Everything to the left of the last column is you running your model on someone
else's computer. The last column is someone else running their model.

## What you actually buy

Moving right on the spectrum, you get:

- **Autoscaling** — capacity that tracks demand without you writing it
- **TLS and a stable URL** — real work you no longer do
- **Health monitoring and restarts** — the orchestration around your module 6 readiness endpoint
- **A deployment path** that does not require understanding the infrastructure

And you give up:

- **Control over the serving engine** and its configuration
- **Some portability** — though far less than you might think, if you bring your own container
- **Margin** — the platform's markup over raw compute, which is how they stay in business

## The decision framework

Five questions. The specifics of any platform will change; these will not.

**1. How much traffic, and how variable?**
Steady traffic favours persistent capacity. Spiky traffic favours something that scales to zero.

**2. How sensitive is latency?**
Scale-to-zero means some users pay a cold start. Whether that is acceptable is a product question.

**3. How much operations time do you have?**
**Engineers systematically undervalue this.** An hour a week of your time managing infrastructure
is, at most salaries, more expensive than a great deal of platform markup.

**4. Do you need a specific model or a fine-tune?**
If yes, commercial APIs are out and the rest of the spectrum is open.

**5. Are there data-residency or privacy constraints?**

> **Question 5 often decides the matter before cost is consulted.**
>
> For many organizations the reason to self-host is not price. It is that the data cannot leave a
> particular network or jurisdiction. A cost analysis that ignores this is answering a question
> nobody asked.

## Three organizations, three correct answers

**A startup. 500 requests/day. One engineer.**
→ **Managed endpoint with scale-to-zero.** Their engineer's time is worth far more than the markup,
and 500 requests a day cannot justify a dedicated GPU sitting idle 99% of the time.

**A scale-up. 50 requests/second, steady. A platform team.**
→ **Self-hosted or rented pods** (module 7, lesson 7.3). At that volume the accumulated markup exceeds the salary cost of
managing it, and utilization is high enough that dedicated capacity is genuinely efficient.

**A hospital. Moderate traffic. Strict data residency.**
→ **Self-hosted, on-premises.** Cost is not the deciding factor, and the analysis should say so
rather than pretending the constraint is economic.

## Practice

Place each on the spectrum and give the deciding factor in one sentence.

**1.** An internal tool for 30 employees, used a few times a day each, built by a team with no
infrastructure experience.

**2.** A consumer app with unpredictable traffic spikes, currently spending $12,000/month on a
commercial API, with an engineering team of eight.

**3.** A legal firm processing client documents, moderate steady volume, subject to
confidentiality obligations.

**4.** A prototype being demoed to investors in two weeks. Nobody knows what the traffic will be.

<details>
<summary>Answers</summary>

**1. Managed endpoint, probably with scale-to-zero.** Deciding factor: no infrastructure
experience. Thirty employees using it a few times a day is trivial volume; the cost of the team
learning to operate GPUs vastly exceeds the platform markup.

**2. Worth investigating self-hosting seriously.** $12,000/month is enough to fund dedicated
capacity and someone's time. Deciding factor: volume high enough that the markup is material, plus
a team large enough to absorb the operational load. The spiky traffic complicates it — you would
need to size for peak or handle burst overflow — and lesson 7.4's arithmetic is exactly how you
would settle it.

**3. Self-hosted or a private endpoint with contractual guarantees.** Deciding factor:
confidentiality obligations, not cost. The analysis starts with what is permitted and only then
considers price.

**4. A commercial API.**

> This is the one people in a self-hosting course forget. You have two weeks, unknown traffic, and
> a demo to deliver. A commercial API needs no infrastructure, no capacity planning, and no GPU
> quota request. Ship the prototype, learn what the traffic actually looks like, and revisit the
> decision with data.
>
> **Recognizing when not to self-host is part of this objective.**
</details>

## Key takeaways

- Deployment is a **spectrum of responsibility**, not a list of products
- You trade control for time; **model choice survives until the commercial API**
- Five deciding questions: traffic volume, traffic variability, latency sensitivity, ops capacity,
  and data constraints
- Engineers systematically **undervalue their own operations time**
- Data-residency constraints frequently decide the question before cost is considered
- **Sometimes the right answer is not to self-host**

## What's next

Start at the managed end of the spectrum, where the platform does the most and you do the least —
and see what it costs in both dollars and control.
