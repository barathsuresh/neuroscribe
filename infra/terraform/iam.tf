# SageMaker execution role, scoped to exactly what the endpoint needs:
# read the model artifact from S3, and write logs/metrics. Not admin, not
# broad S3 access to the whole account.

data "aws_iam_policy_document" "sagemaker_assume_role" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["sagemaker.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "sagemaker_execution" {
  name               = "neuroscribe-sagemaker-execution-role"
  assume_role_policy = data.aws_iam_policy_document.sagemaker_assume_role.json
}

data "aws_iam_policy_document" "sagemaker_s3_read" {
  statement {
    sid     = "ReadModelArtifact"
    actions = ["s3:GetObject"]
    resources = [
      "${var.model_bucket_arn}/*",
    ]
  }

  statement {
    sid       = "ListModelBucket"
    actions   = ["s3:ListBucket"]
    resources = [var.model_bucket_arn]
  }
}

resource "aws_iam_policy" "sagemaker_s3_read" {
  name        = "neuroscribe-sagemaker-s3-read"
  description = "Read-only access to the model artifact bucket, nothing else"
  policy      = data.aws_iam_policy_document.sagemaker_s3_read.json
}

resource "aws_iam_role_policy_attachment" "sagemaker_s3_read" {
  role       = aws_iam_role.sagemaker_execution.name
  policy_arn = aws_iam_policy.sagemaker_s3_read.arn
}

# Scoped to exactly the log group SageMaker endpoints write to — not the
# AWS-managed CloudWatchLogsFullAccess policy, which grants far more
# (including deleting arbitrary log groups across the account).
data "aws_iam_policy_document" "sagemaker_cloudwatch" {
  statement {
    sid = "SageMakerEndpointLogs"
    actions = [
      "logs:CreateLogGroup",
      "logs:CreateLogStream",
      "logs:PutLogEvents",
      "logs:DescribeLogStreams",
    ]
    resources = [
      "arn:aws:logs:${var.aws_region}:${data.aws_caller_identity.current.account_id}:log-group:/aws/sagemaker/Endpoints/*",
    ]
  }
}

resource "aws_iam_policy" "sagemaker_cloudwatch" {
  name        = "neuroscribe-sagemaker-cloudwatch-logs"
  description = "Write access to this endpoint's own CloudWatch log group only"
  policy      = data.aws_iam_policy_document.sagemaker_cloudwatch.json
}

resource "aws_iam_role_policy_attachment" "sagemaker_cloudwatch" {
  role       = aws_iam_role.sagemaker_execution.name
  policy_arn = aws_iam_policy.sagemaker_cloudwatch.arn
}

# SageMaker must pull the HuggingFace DLC image from AWS's own DLC ECR
# account (763104351884) before the endpoint can start — missing this
# caused the first real apply attempt to fail with "does not have
# BatchGetImage permission". Scoped to that one repository, not all of ECR.
# ecr:GetAuthorizationToken has no resource-level permissions in AWS's IAM
# model (it must be "*") — see AWS's own ECR IAM policy examples.
data "aws_iam_policy_document" "sagemaker_ecr_pull" {
  statement {
    sid       = "ECRAuth"
    actions   = ["ecr:GetAuthorizationToken"]
    resources = ["*"]
  }

  statement {
    sid = "PullDLCImage"
    actions = [
      "ecr:BatchGetImage",
      "ecr:GetDownloadUrlForLayer",
    ]
    resources = [
      "arn:aws:ecr:${var.aws_region}:763104351884:repository/huggingface-pytorch-inference",
    ]
  }
}

resource "aws_iam_policy" "sagemaker_ecr_pull" {
  name        = "neuroscribe-sagemaker-ecr-pull"
  description = "Pull access to the HuggingFace inference DLC image only, not all of ECR"
  policy      = data.aws_iam_policy_document.sagemaker_ecr_pull.json
}

resource "aws_iam_role_policy_attachment" "sagemaker_ecr_pull" {
  role       = aws_iam_role.sagemaker_execution.name
  policy_arn = aws_iam_policy.sagemaker_ecr_pull.arn
}

# IAM permission attachment is eventually consistent — SageMaker attempting
# the ECR image pull immediately after attachment can still see the old
# (permission-less) state for a short window. Observed directly: adding the
# ECR pull policy fixed the *policy*, but the endpoint still failed with the
# same BatchGetImage error on the very next apply, seconds later. A short
# deliberate wait before creating the endpoint is the standard fix for this.
resource "time_sleep" "wait_for_iam_propagation" {
  depends_on = [
    aws_iam_role_policy_attachment.sagemaker_s3_read,
    aws_iam_role_policy_attachment.sagemaker_ecr_pull,
    aws_iam_role_policy_attachment.sagemaker_cloudwatch,
  ]
  create_duration = "30s"
}
