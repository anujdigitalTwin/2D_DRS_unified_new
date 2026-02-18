class AuthConfigError(RuntimeError):
    """Raised when required auth configuration is missing or invalid."""


class ServiceTokenAcquisitionError(RuntimeError):
    """Raised when the service fails to acquire an access token from the Auth Server."""


class AuthServerRequestError(RuntimeError):
    """Raised when a request to the Auth Server fails after retries / error handling."""


