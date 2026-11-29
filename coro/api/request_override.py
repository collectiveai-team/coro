"""The error of a ``coro_`` request parameter whose value the server cannot use."""

from __future__ import annotations


class InvalidRequestOverride(ValueError):
    """A request set a ``coro_`` override parameter to a value the server cannot use.

    Each endpoint maps it to its own error shape: a 400 on the HTTP endpoints,
    and an ``Error`` frame with ``description`` on the WebSocket.
    """

    description = "Invalid request override"

    def __init__(self, message: str, *, param: str) -> None:
        super().__init__(message)
        self.message = message
        self.param = param
