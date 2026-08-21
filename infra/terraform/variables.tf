variable "aws_region" {
  description = "AWS region to deploy into"
  type        = string
  default     = "us-east-1"
}

variable "instance_type" {
  description = <<-EOT
    SageMaker endpoint instance type. Defaults to ml.g5.xlarge (24GB A10G),
    not ml.g4dn.xlarge (16GB T4): the merged gemma-4-E4B-it model is ~15.1GB
    at bf16, which leaves only ~1GB of headroom on a T4 for KV-cache and
    activations — a real OOM risk, not just slower inference. g4dn.xlarge is
    still a valid override if you want to test that tradeoff yourself.
  EOT
  type        = string
  default     = "ml.g5.xlarge"
}

variable "model_artifact_s3_path" {
  description = "S3 URI to model.tar.gz (output of scripts/upload_to_s3.py), e.g. s3://my-bucket/neuroscribe/model.tar.gz"
  type        = string
}

variable "huggingface_dlc_image_uri" {
  description = <<-EOT
    Full ECR image URI for the HuggingFace PyTorch Inference DLC, e.g.
    763104351884.dkr.ecr.<region>.amazonaws.com/huggingface-pytorch-inference:<pytorch>-transformers<ver>-gpu-py<ver>-cu<ver>-ubuntu<ver>

    No sensible default is set here deliberately: available image tags
    change over time and the wrong one fails at deploy, not at plan. Look up
    the current tag for your region before applying:
      aws ecr describe-images --region <region> --registry-id 763104351884 \
        --repository-name huggingface-pytorch-inference --query 'sort_by(imageDetails,&imagePushedAt)[-10:]'
    or check https://github.com/aws/deep-learning-containers/blob/master/available_images.md
  EOT
  type        = string
}

variable "endpoint_name" {
  description = "Name for the SageMaker endpoint"
  type        = string
  default     = "neuroscribe-gemma-endpoint"
}

variable "model_bucket_arn" {
  description = "ARN of the S3 bucket holding the model artifact, for the IAM read policy (e.g. arn:aws:s3:::my-bucket)"
  type        = string
}
