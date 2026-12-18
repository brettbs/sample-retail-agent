"""Secure secret loader with Google Cloud Secret Manager and local .env fallback.

When ``GCP_PROJECT_ID`` is configured, secrets are fetched from Google Cloud Secret
Manager (``projects/{project_id}/secrets/{secret_id}/versions/latest``). When
running locally without ``GCP_PROJECT_ID``, secrets are resolved from environment
variables / ``.env`` via ``python-dotenv``. Zero secret values are ever hardcoded
or emitted to logs.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, Optional

from dotenv import load_dotenv

logger = logging.getLogger(__name__)

_PLACEHOLDER_MARKERS = frozenset(
    {
        "your-gemini-api-key-here",
        "changeme",
        "replace-me",
        "placeholder",
    }
)


class SecretNotFoundError(RuntimeError):
    """Raised when a required secret cannot be resolved from Secret Manager or env."""


class SecretManagerLoader:
    """Resolves application secrets from Google Cloud Secret Manager or local env."""

    def __init__(
        self,
        project_id: Optional[str] = None,
        client: Optional[Any] = None,
        dotenv_path: Optional[str] = None,
    ) -> None:
        self._explicit_project_id = project_id
        self._client = client
        self._dotenv_path = dotenv_path
        self._dotenv_loaded = False
        self._cache: Dict[str, str] = {}

    @property
    def project_id(self) -> Optional[str]:
        """Return the active GCP project ID if configured."""
        self._ensure_dotenv_loaded()
        value = self._explicit_project_id
        if value is None:
            value = os.getenv("GCP_PROJECT_ID", "").strip()
        return value or None

    def _ensure_dotenv_loaded(self) -> None:
        if not self._dotenv_loaded:
            load_dotenv(dotenv_path=self._dotenv_path, override=False)
            self._dotenv_loaded = True

    def _get_gcp_client(self) -> Any:
        if self._client is not None:
            return self._client
        try:
            from google.cloud import secretmanager  # type: ignore[import-not-found]
        except ImportError as exc:
            raise SecretNotFoundError(
                "google-cloud-secret-manager is not installed; install the [gcp] extra "
                "or unset GCP_PROJECT_ID to use local .env secrets."
            ) from exc
        self._client = secretmanager.SecretManagerServiceClient()
        return self._client

    def _fetch_from_gcp_secret_manager(self, secret_name: str, version: str = "latest") -> str:
        project_id = self.project_id
        if not project_id:
            raise SecretNotFoundError("GCP_PROJECT_ID is not configured.")
        resource_name = f"projects/{project_id}/secrets/{secret_name}/versions/{version}"
        client = self._get_gcp_client()
        response = client.access_secret_version(request={"name": resource_name})
        payload = response.payload.data.decode("utf-8").strip()
        if not payload:
            raise SecretNotFoundError(f"Secret '{secret_name}' in Secret Manager is empty.")
        return payload

    def get_secret(
        self,
        secret_name: str,
        *,
        env_var: Optional[str] = None,
        allow_env_fallback: bool = True,
        required: bool = True,
        reject_placeholders: bool = True,
        use_cache: bool = True,
    ) -> Optional[str]:
        """Retrieve a secret from Secret Manager (if GCP_PROJECT_ID set) or environment.

        Args:
            secret_name: Secret name in Secret Manager (also default env var name).
            env_var: Optional override for the local environment variable name.
            allow_env_fallback: Fall back to environment variables if Secret Manager fails.
            required: Raise ``SecretNotFoundError`` when no value is found.
            reject_placeholders: Treat ``.env.example`` placeholder strings as unset.
            use_cache: Return cached secret values across repeated lookups.

        Returns:
            The resolved secret string, or ``None`` if ``required=False`` and unset.
        """
        self._ensure_dotenv_loaded()
        cache_key = f"{self.project_id or 'local'}:{secret_name}:{env_var or secret_name}"
        if use_cache and cache_key in self._cache:
            return self._cache[cache_key]

        value: Optional[str] = None
        if self.project_id:
            try:
                value = self._fetch_from_gcp_secret_manager(secret_name)
                logger.info(
                    "Resolved secret '%s' from Google Cloud Secret Manager (project=%s).",
                    secret_name,
                    self.project_id,
                )
            except Exception as exc:
                logger.warning(
                    "Secret Manager lookup failed for '%s' (%s); allow_env_fallback=%s.",
                    secret_name,
                    type(exc).__name__,
                    allow_env_fallback,
                )
                if not allow_env_fallback:
                    raise SecretNotFoundError(
                        f"Failed to retrieve secret '{secret_name}' from Secret Manager."
                    ) from exc

        if not value:
            target_env = env_var or secret_name
            env_value = os.getenv(target_env, "").strip()
            if env_value:
                value = env_value

        if value and reject_placeholders and value.lower() in _PLACEHOLDER_MARKERS:
            value = None

        if not value:
            if required:
                raise SecretNotFoundError(
                    f"Required secret '{secret_name}' is not configured. "
                    "Set GCP_PROJECT_ID for Secret Manager or populate your local .env file."
                )
            return None

        if use_cache:
            self._cache[cache_key] = value
        return value

    def describe_source(self, secret_name: str, env_var: Optional[str] = None) -> Dict[str, Any]:
        """Return redaction-safe metadata showing how a secret would be resolved."""
        self._ensure_dotenv_loaded()
        target_env = env_var or secret_name
        env_raw = os.getenv(target_env, "").strip()
        env_configured = bool(env_raw) and env_raw.lower() not in _PLACEHOLDER_MARKERS
        return {
            "secret_name": secret_name,
            "backend": "gcp_secret_manager" if self.project_id else "local_env",
            "gcp_project_configured": bool(self.project_id),
            "env_var_configured": env_configured,
        }

    def clear_cache(self) -> None:
        """Clear all cached secret values."""
        self._cache.clear()


_DEFAULT_LOADER = SecretManagerLoader()


def get_secret(
    secret_name: str,
    *,
    env_var: Optional[str] = None,
    allow_env_fallback: bool = True,
    required: bool = True,
    reject_placeholders: bool = True,
) -> Optional[str]:
    """Module-level convenience wrapper around ``SecretManagerLoader.get_secret``."""
    return _DEFAULT_LOADER.get_secret(
        secret_name,
        env_var=env_var,
        allow_env_fallback=allow_env_fallback,
        required=required,
        reject_placeholders=reject_placeholders,
    )


def get_google_api_key(*, required: bool = False) -> Optional[str]:
    """Resolve the Gemini API key via Secret Manager or local ``GOOGLE_API_KEY`` env."""
    return get_secret(
        "GOOGLE_API_KEY",
        env_var="GOOGLE_API_KEY",
        allow_env_fallback=True,
        required=required,
    )


def is_vertex_ai_configured() -> bool:
    """Return True when Vertex AI ADC mode is enabled via standard Google GenAI env vars."""
    use_vertex = os.getenv("GOOGLE_GENAI_USE_VERTEXAI", "").strip().lower() in {
        "1",
        "true",
        "yes",
    }
    project = (
        os.getenv("GOOGLE_CLOUD_PROJECT", "").strip()
        or os.getenv("GCP_PROJECT_ID", "").strip()
    )
    return use_vertex and bool(project)


def describe_secret_source(secret_name: str = "GOOGLE_API_KEY") -> Dict[str, Any]:
    """Return safe diagnostic metadata for the configured secret backend."""
    return _DEFAULT_LOADER.describe_source(secret_name)


def clear_secret_cache() -> None:
    """Reset the default secret loader cache (useful in tests)."""
    _DEFAULT_LOADER.clear_cache()
