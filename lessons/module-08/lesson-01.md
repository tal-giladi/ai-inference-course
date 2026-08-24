# Lesson 8.1 — One Pattern, Three Vocabularies

**Module 8: Cloud Deployment and Capstone** · 12 minutes · Cloud account

---

## Introduction

The final module puts your model where most production LLM systems actually live.

> **⚠️ Check your GPU quota before you start this module**
>
> Cloud accounts have per-region, per-instance-family GPU quotas, and they are frequently **zero by
> default**. Requesting an increase can take **days**.
>
> If your quota is zero and you cannot get it raised in time, there is a documented CPU fallback
> path in lesson 8.4 that completes every deliverable. But check now, not on the day.

> **💰 Expected cost for this module: $2–5.** Same discipline as modules 6 and 7 — teardown
> checklist at the end of lesson 8.4.

## The single most useful idea in this module

**All three hyperscalers implement the same five-step pattern.** Learn the pattern once, then
translate.

1. **Push the image** to a container registry — the cloud's own, authenticated
2. **Register a model** — pointing at the image and, usually, at weights in object storage
3. **Create an endpoint** — choose instance type and count; the platform runs your container behind
   a managed URL
4. **Configure autoscaling** — minimum and maximum instances, and a scaling signal
5. **Wire up monitoring** — metrics and logs to the cloud's observability service

Here is the translation table:

| Step | AWS SageMaker | GCP Vertex AI | Azure ML |
|---|---|---|---|
| Registry | ECR | Artifact Registry | ACR |
| Register | Model | Model | Registered Model |
| Endpoint | Endpoint + Endpoint Config | Endpoint + deployed Model | Online Endpoint + Deployment |
| Scale | Scaling policy | Autoscaling config | Scale settings |
| Observe | CloudWatch | Cloud Monitoring | Azure Monitor |

**Learning one cloud deeply and translating is more efficient than learning three shallowly.** This
course uses AWS SageMaker for its worked examples — chosen on install base, not merit — and the
table is how you move.

## What is genuinely different from module 7

Four things, and each is a reason someone accepts the extra work.

### IAM

Every action is permissioned. This is the **largest single source of first-deployment failures**,
and it is not incidental complexity — it is what makes a platform usable by an organization rather
than by one person with a credit card.

### Your own network

Endpoints can live inside a private network with no public exposure. For many companies this is the
actual reason they are on a hyperscaler at all, and it connects straight back to module 7's fifth
decision question: data residency frequently decides the platform before cost is consulted.

### Integration

Same identity system, same logging, same billing, same compliance boundary as everything else the
organization runs. Unglamorous and genuinely valuable.

### GPU quota

> **⚠️ The constraint that surprises teams late**
>
> You cannot simply request a GPU. Quotas are **per region and per instance family**, are often
> zero by default, and increases take time — sometimes days, occasionally longer for scarce
> hardware.
>
> A team that plans a launch, builds everything, and discovers on deployment day that they cannot
> get four GPU instances in their region has lost a week. **Check quota at the start of a project,
> not at the end.**

## IAM, as a principle

Do not memorize policy syntax. Learn what the endpoint actually needs.

An inference endpoint requires an **execution identity** that can do exactly three things:

1. **Pull the image** from the container registry
2. **Read the weights** from object storage
3. **Write logs and metrics** to the observability service

That is the complete list for a basic deployment. The principle is **least privilege** — grant
exactly those three and nothing else.

The practical advice: **when a deployment fails to start, check permissions first.** The error
messages rarely say "permission denied" clearly; they more often say the image could not be found,
or the endpoint failed to enter service, or nothing at all.

## The five steps, concretely

```bash
# 1. Push the image
aws ecr get-login-password --region eu-west-1 \
    | docker login --username AWS --password-stdin $ACCOUNT.dkr.ecr.eu-west-1.amazonaws.com

docker tag inference-server:latest $ACCOUNT.dkr.ecr.eu-west-1.amazonaws.com/inference:v1
docker push $ACCOUNT.dkr.ecr.eu-west-1.amazonaws.com/inference:v1
```

```python
# 2. Register the model
sagemaker.create_model(
    ModelName="qwen-inference",
    PrimaryContainer={
        "Image": f"{ACCOUNT}.dkr.ecr.eu-west-1.amazonaws.com/inference:v1",
        "Environment": {"MODEL_ID": "Qwen/Qwen2.5-1.5B-Instruct"},
    },
    ExecutionRoleArn=EXECUTION_ROLE,   # the three permissions
)

# 3. Create the endpoint
sagemaker.create_endpoint_config(
    EndpointConfigName="qwen-config",
    ProductionVariants=[{
        "VariantName": "primary",
        "ModelName": "qwen-inference",
        "InstanceType": "ml.g5.xlarge",
        "InitialInstanceCount": 1,
    }],
)

sagemaker.create_endpoint(
    EndpointName="qwen-endpoint",
    EndpointConfigName="qwen-config",
)
```

Steps 4 and 5 attach a scaling policy and a monitoring configuration to the endpoint that now
exists.

**The same five steps in GCP terms:** push to Artifact Registry, upload a Model, deploy it to an
Endpoint, set an autoscaling config, view it in Cloud Monitoring. **In Azure terms:** push to ACR,
create a Registered Model, create an Online Endpoint with a Deployment, set scale settings, view it
in Azure Monitor.

Different nouns. Same shape.

## A failure you will probably see

```
$ aws sagemaker describe-endpoint --endpoint-name qwen-endpoint

EndpointStatus: Failed
FailureReason: The primary container for production variant primary did not pass
               the ping health check. Please check CloudWatch logs for this endpoint.
```

That message says the container failed a health check. It does **not** say why, and there are at
least three plausible causes:

1. **The execution role cannot pull the image.** Most common. The container never started
2. **The container started but the model failed to load** — often because the role cannot read the
   weights from object storage
3. **The health check timed out** because the model takes longer to load than the platform's grace
   period allows — which is module 6's readiness problem, now in production

**The diagnostic order:** check the logs first (do they exist at all? if not, the container never
ran, so suspect cause 1). Then check whether the role has read access to the weights bucket. Then
check the health check grace period against your measured load time from module 6.

Seeing this once saves an hour of confusion.

## Practice

### 1. Translate

Given this deployment described in AWS terms, write the equivalent sequence in GCP or Azure
vocabulary:

*"Push the image to ECR, create a SageMaker Model with an execution role, create an Endpoint Config
specifying ml.g5.xlarge, create the Endpoint, attach a scaling policy, and view metrics in
CloudWatch."*

<details>
<summary>Answer (GCP)</summary>

Push the image to **Artifact Registry**, upload a **Model** to Vertex AI referencing that image with
a **service account**, create an **Endpoint**, **deploy the Model to the Endpoint** specifying a
machine type with an accelerator, set the **autoscaling configuration** (min/max replica count),
and view metrics in **Cloud Monitoring**.

Note the one structural difference: GCP folds "endpoint config" into the deploy-model step, so it
is four operations rather than five. The pattern is the same; the seams are in slightly different
places.
</details>

### 2. Diagnose permissions

Name the missing permission for each symptom:

**a)** The endpoint fails to start. There are no container logs at all.
**b)** The container starts and logs appear, but it errors while loading the model.
**c)** Everything runs and serves requests, but no metrics appear in the dashboard.

<details>
<summary>Answers</summary>

**a) Registry pull permission.** No logs means the container never ran, which means the image was
never retrieved. The execution role lacks read access to the container registry.

**b) Object storage read permission.** The container ran (hence logs) but could not fetch the
weights. Check the role's access to the specific bucket and path.

**c) Metrics/logs write permission.** The workload is fine; the identity cannot publish
observability data. Easy to miss because the service appears to work.

The pattern to notice: **where the failure occurs in the startup sequence tells you which of the
three permissions is missing.**
</details>

### 3. Plan for quota

You need four GPU instances for a launch in two weeks. What do you check today?

<details>
<summary>Answer</summary>

**Today:**

1. **Current quota** for that specific instance family in that specific region. Not your account's
   overall quota — quotas are per region and per family
2. **Submit an increase request immediately** if it is below four. This is the long-lead item, and
   requests can take days
3. **Confirm the instance family is even offered** in your target region. Not every GPU type exists
   everywhere, and quota on a type that is not available in your region is worthless
4. **Identify a fallback region or instance family** in case the request is denied or delayed

The mistake to avoid is checking quota when you are ready to deploy. By then the two weeks are
gone.
</details>

## Key takeaways

- All three clouds are the **same five steps**: push, register, endpoint, scale, observe
- The vocabulary differs; the shape does not — **learn one, translate with the table**
- **IAM is the main new complexity** and the main cause of first-deployment failure
- Least privilege for an endpoint means three permissions: **pull image, read weights, write logs**
- Where startup fails tells you which permission is missing
- **Check GPU quota early** — per region, per instance family, and increases take days

## What's next

If all three clouds are the same five steps, does the choice matter at all?

For LLM inference specifically, it does — on axes that have surprisingly little to do with the
deployment mechanics.
