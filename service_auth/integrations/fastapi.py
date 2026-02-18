from __future__ import annotations

import httpx
from fastapi import Depends, FastAPI, Request

from ..auth_client import AuthServerClient
from ..config import AuthServiceConfig
from ..token_manager import ServiceTokenManager


AUTH_COMPONENTS_STATE_KEY = "auth_components"


class AuthComponents:
    """
    Container stored in `app.state` so we can inject the same singletons per process.
    """

    def __init__(
        self,
        *,
        config: AuthServiceConfig,
        token_manager: ServiceTokenManager,
        client: AuthServerClient,
        http_client: httpx.AsyncClient,
    ):
        self.config = config
        self.token_manager = token_manager
        self.client = client
        self.http_client = http_client


async def build_auth_components() -> AuthComponents:
    """
    Builds auth components and validates configuration (fail-fast).
    Intended to be called on application startup.
    """
    config = AuthServiceConfig.from_env()

    # Reuse a single AsyncClient (connection pooling) for both token + API calls.
    http_client = httpx.AsyncClient(base_url=config.auth_server_base_url, timeout=httpx.Timeout(10.0))
    token_manager = ServiceTokenManager(config, http_client=http_client, timeout_seconds=10.0)
    client = AuthServerClient(token_manager, http_client=http_client, timeout_seconds=10.0)

    return AuthComponents(config=config, token_manager=token_manager, client=client, http_client=http_client)


async def close_auth_components(components: AuthComponents) -> None:
    # TokenManager/AuthServerClient do not own the shared client in this integration.
    await components.client.aclose()
    await components.token_manager.aclose()
    await components.http_client.aclose()


def install_auth(app: FastAPI) -> None:
    """
    Installs FastAPI startup/shutdown handlers that initialize the auth layer on startup
    and store it on `app.state` for DI access.

    We deliberately avoid overriding `app.router.lifespan_context` to remain compatible
    with other framework lifecycle wiring.
    """

    async def _startup() -> None:
        components = await build_auth_components()
        app.state.__setattr__(AUTH_COMPONENTS_STATE_KEY, components)

    async def _shutdown() -> None:
        components = getattr(app.state, AUTH_COMPONENTS_STATE_KEY, None)
        if components is not None:
            await close_auth_components(components)

    app.add_event_handler("startup", _startup)
    app.add_event_handler("shutdown", _shutdown)


def get_auth_components(request: Request) -> AuthComponents:
    return getattr(request.app.state, AUTH_COMPONENTS_STATE_KEY)


def get_auth_server_client(components: AuthComponents = Depends(get_auth_components)) -> AuthServerClient:
    return components.client


