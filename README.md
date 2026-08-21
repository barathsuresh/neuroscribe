# neuroscribe

MRI tumor segmentation produces a mask, not a report. This project closes that gap: it takes MONAI segmentation output, extracts structured tumor measurements, and generates radiology-style text from those measurements with a finetuned LLM — with an explicit check that every number in the generated text traces back to the structured data. Built as a full pipeline: segmentation, feature extraction, synthetic report generation, groundedness validation, QLoRA finetuning, evaluation, and a real cloud deployment.

## Pipeline

```
MRI volume (BraTS2020)
    │
    ▼
Segmentation ──▶ Extraction ──▶ Generation ──▶ Validation ──▶ Training ──▶ Evaluation ──▶ Serving
```

| Stage | What it does | Tool/library |
|---|---|---|
| Segmentation | MRI volume → tumor mask (necrotic core, edema, enhancing) | MONAI (pretrained `brats_mri_segmentation` bundle) |
| Extraction | Mask → structured measurements (volumes, centroid, hemisphere, lobe) | numpy, pydantic |
| Generation | Structured measurements → synthetic report/QA text pairs | NVIDIA NIM teacher model |
| Validation | Report text vs. structured data — numeric grounding + LLM judge | Custom two-layer checker |
| Training | QLoRA finetune on validated pairs | Unsloth, PEFT, bitsandbytes |
| Evaluation | Base vs. finetuned comparison: groundedness, ROUGE-L, BERTScore | Custom harness |
| Serving | FastAPI inference server, and a real-time SageMaker endpoint | FastAPI, Terraform, boto3 |

## Results

### Dataset
- 200 BraTS2020 patients, split 160 / 20 / 20 (train / val / test) by patient ID — no patient appears in more than one split.
- 1,187 validated (report + QA) training rows total: 949 train, 119 val, 119 test.
- Of 1,200 generated rows submitted to validation, 1,187 passed (98.9% pass rate); 13 failed numeric grounding or the LLM judge and were excluded.

### Finetuned model, held-out test set (119 rows, 20 patients)

| Metric | Base | Finetuned | Delta |
|---|---|---|---|
| Groundedness pass rate | 99.2% | 99.2% | +0.0pp |
| Numeric hallucination rate | 0.0% | 0.0% | +0.0pp |
| ROUGE-L | 0.494 | 0.754 | +0.260 |
| BERTScore F1 | 0.875 | 0.959 | +0.084 |

By row type (ROUGE-L, base → finetuned): concise clinical note 0.426 → 0.689, detailed report 0.384 → 0.846, plain language summary 0.283 → 0.544, QA 0.626 → 0.817.

Finetuning did not change groundedness — the base model was already grounded on this data. What it changed was style: ROUGE-L and BERTScore both moved substantially, meaning finetuning taught the model to match this project's report format and phrasing, not to stop hallucinating numbers (there wasn't a hallucination problem to fix here).

### Segmentation accuracy (known bound, not this project's model)
The MONAI bundle is pretrained, not finetuned in this project. Its own published validation Dice scores: whole tumor 0.903, tumor core 0.856, enhancing tumor 0.791, mean 0.852. Measured on 200 patients here (predicted mask vs. ground truth), 55 patients (27.5%) had a whole-tumor volume delta greater than 15%, with a mean absolute delta of 12.9% across all 200. Downstream report text is only as accurate as this segmentation step.

## Deployment

Deployed the merged model (LoRA adapter merged into `google/gemma-4-E4B-it` via `peft.merge_and_unload()`) to a real-time AWS SageMaker endpoint on `ml.g5.xlarge`, provisioned with Terraform (`infra/terraform/`): IAM role scoped to exactly what the endpoint needs (S3 read, CloudWatch logs, ECR pull — no managed/admin policies), SageMaker model, endpoint configuration, and endpoint.

Tested against the live endpoint with real inference calls via boto3 — one report-generation request, one QA request — both returned correctly grounded output (a 49.1% enhancing-tumor ratio matching the input math exactly). This tested the LLM-serving path only, not the full MRI-to-report pipeline; segmentation and extraction were not run against a deployed endpoint.

Torn down after verification (`terraform destroy`) — confirmed zero SageMaker endpoints, models, or IAM roles remaining in the account. Endpoint was up for under an hour total across all apply attempts.

## Stack

Python, PyTorch, MONAI, Transformers, Unsloth, PEFT, bitsandbytes, FastAPI, boto3, Terraform, AWS SageMaker, pydantic, pytest.

## Repository structure

```
configs/            # per-stage YAML configs (segmentation, extraction, generation, training, evaluation, validation, serving)
data/
├── raw/             # BraTS2020 source data
├── processed/        # segmentation output, extracted features, GT-vs-predicted diffs
└── synthetic/
    ├── raw/          # generated report/QA pairs, pre-validation
    ├── validated/     # passed.jsonl / failed.jsonl
    └── final/         # train/val/test splits, eval_results.json, predictions
infra/terraform/     # SageMaker deployment (main.tf, iam.tf, sagemaker.tf, variables.tf, outputs.tf)
notebooks/           # train_qlora.ipynb (Colab QLoRA finetuning + LoRA merge)
results/             # base_vs_finetuned_comparison.md/.json
scripts/             # upload_to_s3.py, test_sagemaker_endpoint.py, segmentation_sanity_check.py, etc.
src/
├── segmentation/     # MONAI bundle inference
├── extraction/       # mask -> structured TumorFeatures
├── generation/       # synthetic report/QA generation
├── validation/       # numeric grounding + LLM judge
├── training/          # dataset prep for QLoRA
├── evaluation/        # eval harness
└── serving/           # FastAPI app, model loading, generation pipeline
tests/               # pytest, mirrors src/ layout
```

## Known limitations

- Segmentation uses a pretrained MONAI bundle, not finetuned on this project's data or split.
- Training data is entirely synthetic: LLM-generated (NVIDIA NIM), filtered by groundedness validation, not written or reviewed by a radiologist.
- Serving was verified two separate ways that were never tested together: the FastAPI app (`src/serving/`) runs the full MRI → segmentation → extraction → LLM pipeline locally with base model + LoRA adapter (not merged); the SageMaker endpoint serves the merged model and was only tested with pre-extracted structured features, not a real MRI file end-to-end.
- The FastAPI server's LLM path is verified on CUDA; Apple Silicon (MPS) runs in an unquantized, unsupported fallback mode; CPU-only refuses to load the LLM at all (segmentation/extraction still work without a GPU).

## Process note

Most of the real bugs in this project only surfaced when checked against actual data or docs, not from reasoning about the code in isolation. Examples: a LaTeX `\text{}`/exponent artifact in base-model output was making the numeric grounding regex misread `^3` as an unsupported number, which made the base model look like it hallucinated on 66% of outputs when it actually didn't; the SageMaker deployment's HuggingFace container auto-detected the wrong inference task from the model's config and had to be overridden explicitly; and QA rows were being served with the wrong system prompt relative to how they were actually trained, found by diffing `prepare_dataset.py` against `pipeline.py` directly rather than assuming they matched.
