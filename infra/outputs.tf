output "cloud_run_service_url" {
  description = "HTTPS URL of the deployed Northstar Retail Ops Agent Cloud Run v2 service."
  value       = google_cloud_run_v2_service.agent.uri
}

output "artifact_registry_repository" {
  description = "Full Docker Artifact Registry repository path for pushing agent container images."
  value       = "${var.region}-docker.pkg.dev/${var.project_id}/${google_artifact_registry_repository.agent.repository_id}"
}

output "service_account_email" {
  description = "Email address of the least-privilege runtime service account."
  value       = google_service_account.agent.email
}

output "secret_manager_secret_id" {
  description = "Full Secret Manager resource ID for the GOOGLE_API_KEY secret."
  value       = google_secret_manager_secret.google_api_key.id
}

output "agent_engine_staging_bucket" {
  description = "GCS staging bucket URI for Vertex AI Agent Engine and agents-cli deployments."
  value       = google_storage_bucket.agent_engine_staging.url
}
