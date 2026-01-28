from __future__ import annotations

import os
from dataclasses import dataclass
from urllib.parse import urlparse

from .exceptions import AuthConfigError


def _require_env(name: str) -> str:
    v = os.getenv(name)
    if v is None or not v.strip():
        raise AuthConfigError(f"Missing required environment variable: {name}")
    return v.strip()


def _get_int_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    try:
        return int(raw)
    except ValueError as e:
        raise AuthConfigError(f"Invalid integer for {name}: {raw!r}") from e


def _normalize_base_url(url: str) -> str:
    # Accept either "https://host" or "https://host/" and normalize to no trailing slash.
    u = url.strip()
    if u.endswith("/"):
        u = u[:-1]
    parsed = urlparse(u)
    if not parsed.scheme or not parsed.netloc:
        raise AuthConfigError(
            "AUTH_SERVER_BASE_URL must be an absolute URL like 'https://auth.example.com'"
        )
    return u


@dataclass(frozen=True, slots=True)
class AuthServiceConfig:
    """
    Configuration for authenticating *this service* to the external Auth Server using
    OAuth Client Credentials.
    """

    auth_server_base_url: str
    service_client_id: str
    service_client_secret: str
    service_token_refresh_skew_seconds: int = 300

    # Not requested in STEP 1, but referenced in the request body description.
    oauth_grant_type: str = "client_credentials"

    @classmethod
    def from_env(cls) -> "AuthServiceConfig":
        base_url = _normalize_base_url(_require_env("AUTH_SERVER_BASE_URL"))
        client_id = _require_env("SERVICE_CLIENT_ID")
        client_secret = _require_env("SERVICE_CLIENT_SECRET")
        skew = _get_int_env("SERVICE_TOKEN_REFRESH_SKEW_SECONDS", 300)
        if skew < 0:
            raise AuthConfigError("SERVICE_TOKEN_REFRESH_SKEW_SECONDS must be >= 0")

        grant_type = os.getenv("OAUTH_GRANT_TYPE", "client_credentials").strip() or "client_credentials"

        return cls(
            auth_server_base_url=base_url,
            service_client_id=client_id,
            service_client_secret=client_secret,
            service_token_refresh_skew_seconds=skew,
            oauth_grant_type=grant_type,
        )


