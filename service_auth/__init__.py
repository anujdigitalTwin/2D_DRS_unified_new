"""
Service authentication layer (OAuth client credentials) for calling the external Auth Server.

This package is intentionally framework-agnostic. See `service_auth/integrations/fastapi.py`
for a thin FastAPI adapter.
"""

from .config import AuthServiceConfig
from .exceptions import (
    AuthConfigError,
    AuthServerRequestError,
    ServiceTokenAcquisitionError,
)
from .auth_client import AuthServerClient
from .token_manager import ServiceTokenManager

__all__ = [
    "AuthServiceConfig",
    "AuthConfigError",
    "AuthServerRequestError",
    "ServiceTokenAcquisitionError",
    "AuthServerClient",
    "ServiceTokenManager",
]


