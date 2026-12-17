"""PII redaction utilities with local regex scrubbing and optional Cloud DLP adapter.

Scrubs synthetic and real PII patterns (emails, US/international phone numbers,
13-19 digit payment card references, and street addresses) from free text and
nested structured payloads before they reach logs or persistent memory stores.
"""

from __future__ import annotations

import logging
import os
import re
from typing import Any, Dict, FrozenSet, List, Optional, Tuple

logger = logging.getLogger(__name__)

EMAIL_REDACTED = "[REDACTED_EMAIL]"
PHONE_REDACTED = "[REDACTED_PHONE]"
CARD_REDACTED = "[REDACTED_CARD]"
ADDRESS_REDACTED = "[REDACTED_ADDRESS]"

_EMAIL_RE = re.compile(
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
)

# Match 13-19 digit payment cards using consistent separators (dashes, spaces, or digits).
_CARD_CANDIDATE_RE = re.compile(
    r"(?<![A-Za-z0-9])("
    r"\d{4}(?:-\d{4}){2,3}(?:-\d{1,3})?"
    r"|\d{4}-\d{6}-\d{5}"
    r"|\d{4}(?: \d{4}){2,3}(?: \d{1,3})?"
    r"|\d{4} \d{6} \d{5}"
    r"|\d{13,19}"
    r")(?![A-Za-z0-9])"
)

_STREET_SUFFIXES = (
    r"(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Drive|Dr|Lane|Ln|Way|"
    r"Court|Ct|Terrace|Ter|Place|Pl|Circle|Cir|Parkway|Pkwy|Trail|Trl|"
    r"Highway|Hwy|Loop)"
)

_STREET_TOKEN = r"(?:[A-Za-z][A-Za-z.'-]*|\d{1,3}(?:st|nd|rd|th))"

_ADDRESS_RE = re.compile(
    rf"(?<![-\w])\d{{1,6}}[ \t]+(?:{_STREET_TOKEN}[ \t]+){{1,4}}{_STREET_SUFFIXES}\.?"
    rf"(?:,?[ \t]+(?:Apt|Suite|Ste|Unit|#)[ \t]*[A-Za-z0-9-]+)?"
    rf"(?:,[ \t]*[A-Za-z][A-Za-z .'-]{{1,30}},[ \t]*[A-Z]{{2}}(?:[ \t]+\d{{5}}(?:-\d{{4}})?)?)?",
    re.IGNORECASE,
)

# US/NANP phones (e.g., 206-555-0142, (206) 555-0142, +1 206-555-0142, 206.555.0142)
_US_PHONE_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:\+?1[-.\s]?)?(?:\(\d{3}\)|\d{3})[-.\s]\d{3}[-.\s]\d{4}(?![A-Za-z0-9])"
)

# International phones starting with '+' and country code (e.g., +44 20 7946 0958)
_INTL_PHONE_RE = re.compile(
    r"(?<![A-Za-z0-9])\+[1-9]\d{0,2}(?:[-.\s]?\(?\d{1,4}\)?){2,5}(?![A-Za-z0-9])"
)

_EMAIL_KEYS: FrozenSet[str] = frozenset(
    {"email", "customer_email", "user_email", "contact_email", "email_address"}
)
_PHONE_KEYS: FrozenSet[str] = frozenset(
    {"phone", "customer_phone", "phone_number", "mobile", "telephone", "contact_phone"}
)
_ADDRESS_KEYS: FrozenSet[str] = frozenset(
    {
        "address",
        "shipping_address",
        "billing_address",
        "street_address",
        "home_address",
        "mailing_address",
    }
)
_CARD_KEYS: FrozenSet[str] = frozenset(
    {
        "card",
        "card_number",
        "payment_card",
        "payment_card_ref",
        "credit_card",
        "cc_number",
        "pan",
    }
)


def _replace_card_match(match: re.Match) -> str:
    raw = match.group(0)
    digit_count = sum(ch.isdigit() for ch in raw)
    if 13 <= digit_count <= 19:
        return CARD_REDACTED
    return raw


def _replace_intl_phone_match(match: re.Match) -> str:
    raw = match.group(0)
    digit_count = sum(ch.isdigit() for ch in raw)
    if 10 <= digit_count <= 15:
        return PHONE_REDACTED
    return raw


def _placeholder_for_key(key: str) -> Optional[str]:
    normalized = key.strip().lower()
    if normalized in _EMAIL_KEYS or normalized.endswith("_email"):
        return EMAIL_REDACTED
    if normalized in _PHONE_KEYS or normalized.endswith("_phone"):
        return PHONE_REDACTED
    if normalized in _ADDRESS_KEYS or normalized.endswith("_address"):
        return ADDRESS_REDACTED
    if (
        normalized in _CARD_KEYS
        or normalized.endswith("_card")
        or normalized.endswith("_card_ref")
    ):
        return CARD_REDACTED
    return None


def redact_text(text: str) -> str:
    """Scrub emails, card numbers, street addresses, and phone numbers from text.

    Args:
        text: Input string that may contain customer PII.

    Returns:
        Redacted string with standardized placeholder tokens.
    """
    if not text:
        return text

    scrubbed = _EMAIL_RE.sub(EMAIL_REDACTED, text)
    scrubbed = _CARD_CANDIDATE_RE.sub(_replace_card_match, scrubbed)
    scrubbed = _US_PHONE_RE.sub(PHONE_REDACTED, scrubbed)
    scrubbed = _INTL_PHONE_RE.sub(_replace_intl_phone_match, scrubbed)
    scrubbed = _ADDRESS_RE.sub(ADDRESS_REDACTED, scrubbed)
    return scrubbed


def redact_payload(data: Any) -> Any:
    """Recursively scrub PII from dicts, lists, tuples, and strings.

    Values stored under PII-named dictionary keys (such as ``customer_email``,
    ``customer_phone``, ``shipping_address``, ``payment_card_ref``, ``email``,
    ``phone``, ``address``, ``card``) are unconditionally masked with their
    corresponding placeholder token when non-empty.

    Args:
        data: Arbitrary JSON-like payload or primitive value.

    Returns:
        A deep-copied structure with all detected PII redacted.
    """
    if isinstance(data, str):
        return redact_text(data)

    if isinstance(data, dict):
        redacted_dict: Dict[Any, Any] = {}
        for key, value in data.items():
            placeholder = _placeholder_for_key(key) if isinstance(key, str) else None
            if placeholder is not None:
                if value is None or value == "":
                    redacted_dict[key] = value
                elif isinstance(value, (dict, list, tuple)):
                    redacted_dict[key] = redact_payload(value)
                else:
                    redacted_dict[key] = placeholder
            else:
                redacted_dict[key] = redact_payload(value)
        return redacted_dict

    if isinstance(data, list):
        return [redact_payload(item) for item in data]

    if isinstance(data, tuple):
        return tuple(redact_payload(item) for item in data)

    return data


class CloudDlpRedactor:
    """Optional Google Cloud DLP redactor with deterministic local regex fallback.

    Cloud DLP is activated only when both ``GCP_PROJECT_ID`` and
    ``CLOUD_DLP_INSPECT_TEMPLATE`` are configured (or explicitly provided to
    the constructor). A custom ``dlp_client`` can be injected for unit tests.
    """

    DEFAULT_INFO_TYPES: Tuple[str, ...] = (
        "EMAIL_ADDRESS",
        "PHONE_NUMBER",
        "CREDIT_CARD_NUMBER",
        "STREET_ADDRESS",
    )

    def __init__(
        self,
        project_id: Optional[str] = None,
        inspect_template: Optional[str] = None,
        dlp_client: Optional[Any] = None,
    ) -> None:
        self._explicit_project_id = project_id
        self._explicit_inspect_template = inspect_template
        self._dlp_client = dlp_client

    @property
    def project_id(self) -> Optional[str]:
        """Return configured GCP project ID if set."""
        value = (
            self._explicit_project_id
            if self._explicit_project_id is not None
            else os.getenv("GCP_PROJECT_ID", "").strip()
        )
        return value or None

    @property
    def inspect_template(self) -> Optional[str]:
        """Return configured Cloud DLP inspect template name if set."""
        value = (
            self._explicit_inspect_template
            if self._explicit_inspect_template is not None
            else os.getenv("CLOUD_DLP_INSPECT_TEMPLATE", "").strip()
        )
        return value or None

    @property
    def is_enabled(self) -> bool:
        """Return ``True`` when Cloud DLP configuration is active."""
        return bool(self.project_id and self.inspect_template)

    def _get_client(self) -> Any:
        if self._dlp_client is not None:
            return self._dlp_client
        from google.cloud import dlp_v2  # type: ignore[import-not-found]

        self._dlp_client = dlp_v2.DlpServiceClient()
        return self._dlp_client

    def _build_deidentify_request(self, text: str) -> Dict[str, Any]:
        info_types: List[Dict[str, str]] = [
            {"name": info_type} for info_type in self.DEFAULT_INFO_TYPES
        ]
        return {
            "parent": f"projects/{self.project_id}/locations/global",
            "inspect_template_name": self.inspect_template,
            "deidentify_config": {
                "info_type_transformations": {
                    "transformations": [
                        {
                            "info_types": info_types,
                            "primitive_transformation": {
                                "replace_with_info_type_config": {}
                            },
                        }
                    ]
                }
            },
            "item": {"value": text},
        }

    def redact_text(self, text: str) -> str:
        """Redact PII using Cloud DLP when configured, else local regex scrubbing."""
        if not text:
            return text

        if self.is_enabled:
            try:
                client = self._get_client()
                response = client.deidentify_content(
                    request=self._build_deidentify_request(text)
                )
                dlp_value = getattr(getattr(response, "item", None), "value", None)
                if isinstance(dlp_value, str):
                    # Run local regex pass as defense-in-depth on DLP output.
                    return redact_text(dlp_value)
            except Exception as exc:
                logger.warning(
                    "Cloud DLP redaction failed (%s); falling back to local regex redactor.",
                    type(exc).__name__,
                )

        return redact_text(text)

    def redact_payload(self, data: Any) -> Any:
        """Recursively redact a structured payload using DLP (if enabled) + regex."""
        if isinstance(data, str):
            return self.redact_text(data)

        if isinstance(data, dict):
            result: Dict[Any, Any] = {}
            for key, value in data.items():
                placeholder = _placeholder_for_key(key) if isinstance(key, str) else None
                if placeholder is not None:
                    if value is None or value == "":
                        result[key] = value
                    elif isinstance(value, (dict, list, tuple)):
                        result[key] = self.redact_payload(value)
                    else:
                        result[key] = placeholder
                else:
                    result[key] = self.redact_payload(value)
            return result

        if isinstance(data, list):
            return [self.redact_payload(item) for item in data]

        if isinstance(data, tuple):
            return tuple(self.redact_payload(item) for item in data)

        return data
