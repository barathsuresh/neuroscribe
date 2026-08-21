output "endpoint_name" {
  description = "SageMaker endpoint name — used by scripts/test_sagemaker_endpoint.py"
  value       = aws_sagemaker_endpoint.gemma_report_endpoint.name
}

output "endpoint_arn" {
  description = "SageMaker endpoint ARN"
  value       = aws_sagemaker_endpoint.gemma_report_endpoint.arn
}

output "sagemaker_execution_role_arn" {
  description = "IAM role ARN the endpoint runs as"
  value       = aws_iam_role.sagemaker_execution.arn
}
