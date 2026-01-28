from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

import anyio
import httpx

from .config import AuthServiceConfig
from .exceptions import ServiceTokenAcquisitionError


@dataclass(frozen=True, slots=True)
class _TokenState:
    access_token: str
    # Epoch seconds when token expires.
    expires_at: float


class ServiceTokenManager:
    """
    Manages this service's OAuth access token (Client Credentials).

    - Token is stored ONLY in memory.
    - Async-safe lock ensures only one refresh happens at a time.
    - Automatically refreshes when missing, expired, or within refresh skew window.
    """

    def __init__(
        self,
        config: AuthServiceConfig,
        *,
        timeout_seconds: float = 10.0,
        http_client: Optional[httpx.AsyncClient] = None,
    ) -> None:
        self._config = config
        self._timeout = timeout_seconds
        self._lock = anyio.Lock()
        self._token: Optional[_TokenState] = None
        self._owned_client = http_client is None
        self._client = http_client or httpx.AsyncClient(
            base_url=self._config.auth_server_base_url,
            timeout=httpx.Timeout(timeout_seconds),
        )

    @property
    def config(self) -> AuthServiceConfig:
        return self._config

    async def aclose(self) -> None:
        if self._owned_client:
            await self._client.aclose()

    def _needs_refresh(self, *, now: float) -> bool:
        if self._token is None:
            return True
        # Refresh if expired or within skew window.
        refresh_at = self._token.expires_at - float(self._config.service_token_refresh_skew_seconds)
        return now >= refresh_at

    async def get_access_token(self, *, force_refresh: bool = False) -> str:
        """
        Returns a valid access token. Refreshes automatically if needed.

        Args:
            force_refresh: If True, fetch a new token even if the current one is still valid.
        """
        now = time.time()
        if not force_refresh and not self._needs_refresh(now=now):
            # Safe because _needs_refresh validated _token is not None.
            return self._token.access_token  # type: ignore[union-attr]

        async with self._lock:
            # Another waiter may have refreshed while we waited.
            now2 = time.time()
            if not force_refresh and not self._needs_refresh(now=now2):
                return self._token.access_token  # type: ignore[union-attr]

            token_state = await self._fetch_token(now=now2)
            self._token = token_state
            return token_state.access_token

    async def _fetch_token(self, *, now: float) -> _TokenState:
        """
        Calls the Auth Server token endpoint and returns the token + computed expiry.

        Never logs secrets or tokens.
        """
        payload = {
            "grant_type": self._config.oauth_grant_type,
            "client_id": self._config.service_client_id,
            "client_secret": self._config.service_client_secret,
            "scope": "authz:authorize",
        }

        try:
            resp = await self._client.post("/api/oauth/token", json=payload)
        except (httpx.TimeoutException, httpx.NetworkError) as e:
            raise ServiceTokenAcquisitionError("Failed to reach Auth Server token endpoint") from e
        except Exception as e:  # defensive: never leak secrets
            raise ServiceTokenAcquisitionError("Unexpected error calling Auth Server token endpoint") from e

        if resp.status_code >= 400:
            # Avoid returning body verbatim (could include sensitive debug info).
            raise ServiceTokenAcquisitionError(
                f"Auth Server token endpoint returned HTTP {resp.status_code}"
            )

        try:
            data = resp.json()
        except ValueError as e:
            raise ServiceTokenAcquisitionError("Auth Server token endpoint returned invalid JSON") from e

        access_token = (
            data.get("server_access_token")
            or data.get("access_token")  # tolerate standard OAuth key
            or data.get("token")
        )
        if not isinstance(access_token, str) or not access_token.strip():
            raise ServiceTokenAcquisitionError("Token response missing access token")

        expires_in = data.get("expires_in")
        if not isinstance(expires_in, (int, float)) or expires_in <= 0:
            raise ServiceTokenAcquisitionError("Token response missing/invalid expires_in")

        # Compute expiry in epoch seconds. We do not trust client clock drift beyond skew config.
        expires_at = now + float(expires_in)
        return _TokenState(access_token=access_token.strip(), expires_at=expires_at)

    async def force_refresh(self) -> str:
        """Forces token refresh and returns the new token."""
        return await self.get_access_token(force_refresh=True)


