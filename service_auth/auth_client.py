from __future__ import annotations

from typing import Any, Optional

import httpx

from .exceptions import AuthServerRequestError
from .token_manager import ServiceTokenManager


def _looks_like_invalid_token(resp: httpx.Response) -> bool:
    # Heuristics: RFC6750 uses WWW-Authenticate: Bearer error="invalid_token"
    wa = resp.headers.get("www-authenticate", "")
    if "invalid_token" in wa.lower():
        return True
    try:
        body = resp.json()
        # Common patterns: {"error":"invalid_token"} or {"code":"invalid_token"}
        for k in ("error", "code", "message"):
            v = body.get(k)
            if isinstance(v, str) and "invalid_token" in v.lower():
                return True
    except Exception:
        # Ignore JSON parsing errors; fall back to status code only.
        pass
    return False


class AuthServerClient:
    """
    HTTP client wrapper for calling protected Auth Server APIs using a service token.

    - Attaches `Authorization: Bearer <token>` automatically.
    - Retries ONCE on 401/invalid_token by forcing token refresh, then retrying request.
    """

    def __init__(
        self,
        token_manager: ServiceTokenManager,
        *,
        timeout_seconds: float = 10.0,
        http_client: Optional[httpx.AsyncClient] = None,
    ) -> None:
        self._tm = token_manager
        self._timeout = timeout_seconds
        self._owned_client = http_client is None
        # Reuse token manager's base_url if caller didn't pass client.
        self._client = http_client or httpx.AsyncClient(
            base_url=self._tm.config.auth_server_base_url,
            timeout=httpx.Timeout(timeout_seconds),
        )

    async def aclose(self) -> None:
        if self._owned_client:
            await self._client.aclose()

    async def request(
        self,
        method: str,
        url: str,
        *,
        headers: Optional[dict[str, str]] = None,
        params: Optional[dict[str, Any]] = None,
        json: Any = None,
        data: Any = None,
        timeout_seconds: Optional[float] = None,
    ) -> httpx.Response:
        timeout = httpx.Timeout(timeout_seconds or self._timeout)

        async def _do_request() -> httpx.Response:
            token = await self._tm.get_access_token()
            h = dict(headers or {})
            h["Authorization"] = f"Bearer {token}"
            return await self._client.request(
                method=method,
                url=url,
                headers=h,
                params=params,
                json=json,
                data=data,
                timeout=timeout,
            )

        try:
            resp = await _do_request()
        except (httpx.TimeoutException, httpx.NetworkError) as e:
            raise AuthServerRequestError("Failed to reach Auth Server") from e

        if resp.status_code == 401 and _looks_like_invalid_token(resp):
            # Force refresh and retry once.
            await self._tm.force_refresh()
            try:
                resp = await _do_request()
            except (httpx.TimeoutException, httpx.NetworkError) as e:
                raise AuthServerRequestError("Failed to reach Auth Server (after token refresh)") from e

        return resp

    async def get(self, url: str, **kwargs: Any) -> httpx.Response:
        return await self.request("GET", url, **kwargs)

    async def post(self, url: str, **kwargs: Any) -> httpx.Response:
        return await self.request("POST", url, **kwargs)


