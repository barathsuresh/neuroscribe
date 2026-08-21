# =============================================================================
# COST GUARD — READ BEFORE APPLYING
#
# ml.g5.xlarge (default instance_type): ~$1.006/hour (us-east-1, on-demand,
#   as of this writing — verify current pricing at
#   https://aws.amazon.com/sagemaker/pricing/ before applying, rates change).
# ml.g4dn.xlarge (override): ~$0.526/hour, but see variables.tf — the merged
#   model likely won't fit its 16GB T4 without OOM risk.
#
# Billed PER SECOND while the endpoint exists, whether or not you're sending
# it requests. This is meant to be applied, tested, and destroyed in ONE
# SITTING — not left running. After testing:
#
#   terraform destroy
#
# is not optional cleanup, it's the last required step every time.
# =============================================================================

resource "aws_sagemaker_model" "gemma_report_model" {
  # -v2 suffix: forces a new SageMaker Model name rather than replacing the
  # original in place. SageMaker won't let you delete a Model that's still
  # referenced by an in-use endpoint configuration, so the old
  # model+config must be created-then-swapped, not destroyed-then-recreated.
  name               = "neuroscribe-gemma-model-v2"
  execution_role_arn = aws_iam_role.sagemaker_execution.arn

  primary_container {
    image          = var.huggingface_dlc_image_uri
    model_data_url = var.model_artifact_s3_path
    # No HF_MODEL_ID: that would select a Hub download at container startup.
    # This model comes from model_data_url (S3) instead — the HF Inference
    # Toolkit loads whatever's unpacked at /opt/ml/model from model.tar.gz.
    #
    # HF_TASK is required despite that: real deploy showed the toolkit's
    # auto-detection from config.json picked "text2text-generation" for this
    # CausalLM model (wrong — that task doesn't exist in this DLC's pipeline
    # registry, load failed with a 400). Forcing it explicitly avoids the
    # auto-detection entirely.
    environment = {
      HF_TASK = "text-generation"
    }
  }

  depends_on = [
    aws_iam_role_policy_attachment.sagemaker_s3_read,
    aws_iam_role_policy_attachment.sagemaker_ecr_pull,
  ]

  # Real deploy hit this: default destroy-then-create ordering destroyed the
  # old model+config before the endpoint update ran, so the update call
  # referenced a config that no longer existed and failed. create_before_destroy
  # makes the new model/config exist before the endpoint switches to them.
  lifecycle {
    create_before_destroy = true
  }
}

resource "aws_sagemaker_endpoint_configuration" "gemma_report_config" {
  name = "neuroscribe-gemma-endpoint-config-v2"

  production_variants {
    variant_name           = "AllTraffic"
    model_name             = aws_sagemaker_model.gemma_report_model.name
    instance_type          = var.instance_type
    initial_instance_count = 1
  }

  lifecycle {
    create_before_destroy = true
  }
}

resource "aws_sagemaker_endpoint" "gemma_report_endpoint" {
  name                 = var.endpoint_name
  endpoint_config_name = aws_sagemaker_endpoint_configuration.gemma_report_config.name

  # This is the resource that actually triggers the ECR image pull — wait
  # for IAM propagation here specifically (see time_sleep resource in
  # iam.tf for why).
  depends_on = [time_sleep.wait_for_iam_propagation]
}
