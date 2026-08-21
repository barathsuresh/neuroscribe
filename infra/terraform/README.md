# infra/terraform/ — SageMaker deployment

Deploys the finetuned `gemma-4-E4B-it` + LoRA adapter (merged, see below) to
a real-time AWS SageMaker inference endpoint.

## ⚠️ Cost guard — read before applying

**`ml.g5.xlarge` (default): ~$1.006/hour, on-demand, us-east-1**, as of this
writing — verify current pricing at
[aws.amazon.com/sagemaker/pricing](https://aws.amazon.com/sagemaker/pricing/)
before applying, rates change and vary by region.

`ml.g4dn.xlarge` (override, cheaper at ~$0.526/hour) is available but **not
the default** — the merged model is ~15.1GB at bf16, which likely doesn't
fit safely in the T4's 16GB VRAM alongside KV-cache/activations. See
`variables.tf` for the full reasoning.

**Billed per second while the endpoint exists — whether or not you send it
requests.** This is meant to be applied, tested, and destroyed in one
sitting. `terraform destroy` at the end is not optional cleanup, it's the
last required step, every time.

## Prerequisites

1. **Merge the adapter into the base model** — done in
   `notebooks/train_qlora.ipynb` (section 12, "Merge LoRA adapter into base
   model"), in Colab, since merging cleanly needs the full unquantized base
   model in GPU memory. Produces a standalone model directory on Drive.

2. **Upload the merged model to S3**:
   ```bash
   pip install -e ".[serving]"  # for boto3
   python scripts/upload_to_s3.py --model-dir /path/to/merged_model --bucket your-bucket-name
   ```
   Fails clearly with setup instructions if AWS credentials aren't
   configured. Prints the `s3://...` path to use below.

3. **Look up the current HuggingFace DLC image URI** for your region —
   see the comment in `variables.tf` for the exact `aws ecr describe-images`
   command. Don't reuse an old tag from documentation; they change.

4. **Copy and fill in `terraform.tfvars`**:
   ```bash
   cp terraform.tfvars.example terraform.tfvars
   # edit terraform.tfvars: model_artifact_s3_path, model_bucket_arn,
   # huggingface_dlc_image_uri
   ```
   `terraform.tfvars` is gitignored — it will contain account-specific
   values (bucket names, ARNs). Never commit it.

## Command sequence

```bash
terraform init
terraform plan
terraform apply
python scripts/test_sagemaker_endpoint.py
terraform destroy    # ← MUST run this, billed per second while up
```

- `terraform plan` — review what will be created before it costs anything.
  IAM role/policies are free; the endpoint itself is what's billed.
- `terraform apply` — creates the model, endpoint config, and endpoint.
  SageMaker endpoint creation typically takes several minutes (pulling the
  DLC image + model artifact, provisioning the instance) — `apply` will
  wait for it to reach `InService`.
- `python scripts/test_sagemaker_endpoint.py` — reads the endpoint name via
  `terraform output -raw endpoint_name`, sends one real report-generation
  request and one real QA request, prints the actual responses.
- `terraform destroy` — tears down the endpoint, endpoint config, model,
  and IAM role. **Run this before you do anything else after testing.**

## What's not committed (and why)

- `.terraform/`, `*.tfstate*` — state files contain resource ARNs, and
  potentially other account-specific details. Never committed to a public
  repo.
- `*.tfvars` (except `terraform.tfvars.example`) — contains your actual
  bucket name, account-specific ARNs, and the DLC image tag you looked up.
- `.terraform.lock.hcl` **is** committed deliberately (Terraform's own
  recommendation) — it pins provider versions for reproducible `init`, and
  contains no account-specific information.

## Verified vs. not

Run end-to-end against a real AWS account: `terraform apply` reached
`InService`, `scripts/test_sagemaker_endpoint.py` got back real, correctly
grounded report and QA responses from the live endpoint, then
`terraform destroy` was run and confirmed clean (zero endpoints, models, or
IAM roles left in the account). This tested the LLM-serving path only — not
segmentation/extraction, which don't run on this endpoint.

Four real issues surfaced during that run, all fixed in the current
config/scripts (not hypothetical — hit and fixed live):

1. **`ResourceLimitExceeded`** on `ml.g5.xlarge` — fresh AWS accounts start
   with a 0 quota for GPU instance types. Requires a Service Quotas increase
   request before the first apply; not something `terraform validate` can
   catch.
2. **`does not have BatchGetImage permission`** — the execution role needs
   ECR pull access to the HuggingFace DLC image, not just S3 read and
   CloudWatch logs. `iam.tf` now includes a scoped ECR pull policy.
3. Same ECR error again seconds after the policy was attached — IAM
   permission propagation lag. Fixed with a `time_sleep` (30s) between the
   IAM attachment and endpoint creation in `iam.tf`.
4. **`Unknown task text2text-generation`** — the HuggingFace Inference
   Toolkit's task auto-detection picked the wrong task from this model's
   `config.json`. Fixed by forcing `HF_TASK=text-generation` explicitly in
   `sagemaker.tf`'s container environment, rather than relying on
   auto-detection.

Also: a plain-text prompt (no chat template) gets the model to just echo the
input back — it was finetuned on `<|turn>`-wrapped chat-formatted input and
doesn't know what to do with raw concatenated text.
`test_sagemaker_endpoint.py` builds the prompt via the real tokenizer's
`apply_chat_template()`, not string concatenation, for exactly this reason.
