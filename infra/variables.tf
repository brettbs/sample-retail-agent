variable "project_id" {
  description = "Target Google Cloud project ID for deploying the Northstar Retail Ops Agent."
  type        = string

  validation {
    condition     = length(trimspace(var.project_id)) > 0
    error_message = "project_id must be a non-empty Google Cloud project ID."
  }
}

variable "region" {
  description = "Google Cloud region for Cloud Run, Artifact Registry, and Vertex AI resources."
  type        = string
  default     = "us-central1"
}

variable "service_name" {
  description = "Base name used for the Cloud Run service, Artifact Registry repository, and telemetry service name."
  type        = string
  default     = "northstar-retail-agent"
}

variable "image_tag" {
  description = "Container image tag to deploy from Artifact Registry."
  type        = string
  default     = "latest"
}

variable "min_instances" {
  description = "Minimum number of warm Cloud Run container instances."
  type        = number
  default     = 0

  validation {
    condition     = var.min_instances >= 0
    error_message = "min_instances must be greater than or equal to 0."
  }
}

variable "max_instances" {
  description = "Maximum number of Cloud Run container instances for autoscaling."
  type        = number
  default     = 5

  validation {
    condition     = var.max_instances >= 1
    error_message = "max_instances must be greater than or equal to 1."
  }
}

variable "enable_vertex_ai" {
  description = "Whether to configure the agent runtime to call Gemini models via Vertex AI."
  type        = bool
  default     = true
}

variable "enable_cloud_dlp" {
  description = "Whether to grant the runtime service account Cloud DLP permissions for managed PII redaction."
  type        = bool
  default     = false
}

variable "environment" {
  description = "Deployment environment label (dev, staging, or prod)."
  type        = string
  default     = "prod"

  validation {
    condition     = contains(["dev", "staging", "prod"], var.environment)
    error_message = "environment must be one of: dev, staging, prod."
  }
}
