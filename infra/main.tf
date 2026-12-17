terraform {
  required_version = ">= 1.5"

  required_providers {
    google = {
      source  = "hashicorp/google"
      version = ">= 5.30"
    }
  }
}

provider "google" {
  project = var.project_id
  region  = var.region
}

locals {
  common_labels = {
    app         = "northstar-retail-agent"
    environment = var.environment
    managed_by  = "terraform"
  }

  required_apis = toset([
    "run.googleapis.com",
    "secretmanager.googleapis.com",
    "artifactregistry.googleapis.com",
    "aiplatform.googleapis.com",
    "cloudtrace.googleapis.com",
    "logging.googleapis.com",
    "dlp.googleapis.com",
  ])

  agent_project_roles = toset([
    "roles/secretmanager.secretAccessor",
    "roles/aiplatform.user",
    "roles/cloudtrace.agent",
    "roles/logging.logWriter",
  ])

  container_image = "${var.region}-docker.pkg.dev/${var.project_id}/${google_artifact_registry_repository.agent.repository_id}/${var.service_name}:${var.image_tag}"
}

# Enable required Google Cloud APIs for runtime, secrets, observability, and Vertex AI.
resource "google_project_service" "required_apis" {
  for_each = local.required_apis

  project                    = var.project_id
  service                    = each.value
  disable_dependent_services = false
  disable_on_destroy         = false
}

# Docker Artifact Registry repository for the Northstar Retail Ops Agent container images.
resource "google_artifact_registry_repository" "agent" {
  project       = var.project_id
  location      = var.region
  repository_id = var.service_name
  description   = "Container image repository for the Northstar Retail Ops Agent."
  format        = "DOCKER"
  labels        = local.common_labels

  depends_on = [google_project_service.required_apis]
}

# Dedicated least-privilege runtime service account for the agent service.
resource "google_service_account" "agent" {
  project      = var.project_id
  account_id   = "northstar-agent-sa"
  display_name = "Northstar Retail Ops Agent Runtime SA"
  description  = "Least-privilege service account for the Northstar Retail Ops Agent on Cloud Run / Agent Engine."
}

resource "google_project_iam_member" "agent_roles" {
  for_each = local.agent_project_roles

  project = var.project_id
  role    = each.value
  member  = "serviceAccount:${google_service_account.agent.email}"

  depends_on = [google_project_service.required_apis]
}

resource "google_project_iam_member" "agent_dlp_user" {
  count = var.enable_cloud_dlp ? 1 : 0

  project = var.project_id
  role    = "roles/dlp.user"
  member  = "serviceAccount:${google_service_account.agent.email}"

  depends_on = [google_project_service.required_apis]
}

# Secret Manager secret metadata for GOOGLE_API_KEY.
# Secret versions are intentionally NOT managed in Terraform so key material never enters
# version control or Terraform state. Populate out-of-band via:
#   printf '%s' "$GOOGLE_API_KEY" | gcloud secrets versions add GOOGLE_API_KEY --data-file=-
resource "google_secret_manager_secret" "google_api_key" {
  project   = var.project_id
  secret_id = "GOOGLE_API_KEY"
  labels    = local.common_labels

  replication {
    auto {}
  }

  depends_on = [google_project_service.required_apis]
}

resource "google_secret_manager_secret_iam_member" "google_api_key_accessor" {
  project   = google_secret_manager_secret.google_api_key.project
  secret_id = google_secret_manager_secret.google_api_key.secret_id
  role      = "roles/secretmanager.secretAccessor"
  member    = "serviceAccount:${google_service_account.agent.email}"
}

# Cloud Run v2 runtime serving the containerized Northstar Retail Ops Agent / Agent Engine bridge.
resource "google_cloud_run_v2_service" "agent" {
  project  = var.project_id
  name     = var.service_name
  location = var.region
  ingress  = "INGRESS_TRAFFIC_ALL"
  labels   = local.common_labels

  template {
    service_account = google_service_account.agent.email
    timeout         = "300s"

    scaling {
      min_instance_count = var.min_instances
      max_instance_count = var.max_instances
    }

    containers {
      image = local.container_image

      ports {
        container_port = 8080
      }

      resources {
        cpu_idle          = true
        startup_cpu_boost = true

        limits = {
          cpu    = "2"
          memory = "1Gi"
        }
      }

      env {
        name  = "GCP_PROJECT_ID"
        value = var.project_id
      }

      env {
        name  = "GOOGLE_GENAI_USE_VERTEXAI"
        value = var.enable_vertex_ai ? "TRUE" : "FALSE"
      }

      env {
        name  = "GOOGLE_CLOUD_LOCATION"
        value = var.region
      }

      env {
        name  = "OTEL_SERVICE_NAME"
        value = var.service_name
      }

      env {
        name  = "NORTHSTAR_ENVIRONMENT"
        value = var.environment
      }

      env {
        name = "GOOGLE_API_KEY"
        value_source {
          secret_key_ref {
            secret  = google_secret_manager_secret.google_api_key.secret_id
            version = "latest"
          }
        }
      }

      startup_probe {
        initial_delay_seconds = 5
        timeout_seconds       = 3
        period_seconds        = 10
        failure_threshold     = 3

        http_get {
          path = "/healthz"
          port = 8080
        }
      }

      liveness_probe {
        initial_delay_seconds = 15
        timeout_seconds       = 3
        period_seconds        = 30
        failure_threshold     = 3

        http_get {
          path = "/healthz"
          port = 8080
        }
      }
    }
  }

  traffic {
    type    = "TRAFFIC_TARGET_ALLOCATION_TYPE_LATEST"
    percent = 100
  }

  depends_on = [
    google_project_service.required_apis,
    google_secret_manager_secret_iam_member.google_api_key_accessor,
    google_project_iam_member.agent_roles,
  ]
}

# Staging GCS bucket for Vertex AI Agent Engine / agents-cli deployments.
# Pass this bucket's gs:// URI via --staging_bucket when deploying the ADK agent
# directly to Vertex AI Agent Engine (e.g., `adk deploy agent_engine` or `agents-cli`).
resource "google_storage_bucket" "agent_engine_staging" {
  project                     = var.project_id
  name                        = "${var.project_id}-${var.service_name}-staging-${var.environment}"
  location                    = var.region
  storage_class               = "STANDARD"
  uniform_bucket_level_access = true
  public_access_prevention    = "enforced"
  force_destroy               = var.environment != "prod"
  labels                      = local.common_labels

  versioning {
    enabled = true
  }

  lifecycle_rule {
    condition {
      num_newer_versions = 5
    }
    action {
      type = "Delete"
    }
  }

  depends_on = [google_project_service.required_apis]
}
