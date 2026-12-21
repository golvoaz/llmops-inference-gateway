"""Routes a model alias to an OpenAI-compatible backend, with retries and fallback."""

import asyncio
import logging
import os
from dataclasses import dataclass

import httpx

from .config import GatewayConfig, ModelRoute

log = logging.getLogger(__name__)

RETRYABLE_STATUS = {502, 503, 504}


class BackendError(Exception):
    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


@dataclass
class RouteResult:
    body: dict
    alias: str  # alias that actually served the request (differs after fallback)
    backend: str
    fallback_from: str | None = None


class Router:
    def __init__(self, config: GatewayConfig, transport: httpx.AsyncBaseTransport | None = None):
        self.config = config
        self.http = {
            name: httpx.AsyncClient(
                base_url=b.base_url.rstrip("/"),
                timeout=httpx.Timeout(b.timeout_seconds, connect=5.0),
                transport=transport,
            )
            for name, b in config.backends.items()
        }

    async def close(self) -> None:
        await asyncio.gather(*(c.aclose() for c in self.http.values()))

    async def chat(self, alias: str, payload: dict) -> RouteResult:
        route = self.config.models[alias]
        try:
            body = await self._call(route, payload)
            return RouteResult(body=body, alias=alias, backend=route.backend)
        except BackendError as err:
            # Fall back only on availability problems, never on client errors (4xx):
            # a bad request would fail on the fallback model as well.
            if route.fallback and err.status_code >= 500:
                log.warning("falling back from %s to %s: %s", alias, route.fallback, err.detail)
                fb = self.config.models[route.fallback]
                body = await self._call(fb, payload)
                return RouteResult(
                    body=body, alias=route.fallback, backend=fb.backend, fallback_from=alias
                )
            raise

    async def _call(self, route: ModelRoute, payload: dict) -> dict:
        backend = self.config.backends[route.backend]
        headers = {}
        if backend.api_key_env:
            key = os.getenv(backend.api_key_env)
            if not key:
                raise BackendError(503, f"credentials for backend '{route.backend}' missing")
            headers["Authorization"] = f"Bearer {key}"
        body = {**payload, "model": route.model}

        last_error = BackendError(502, "no attempt made")
        for attempt in range(backend.max_retries + 1):
            if attempt:
                await asyncio.sleep(0.2 * 2 ** (attempt - 1))
            try:
                resp = await self.http[route.backend].post(
                    "/chat/completions", json=body, headers=headers
                )
            except httpx.TimeoutException:
                last_error = BackendError(504, f"backend '{route.backend}' timed out")
                continue
            except httpx.TransportError as exc:
                last_error = BackendError(502, f"backend '{route.backend}' unreachable: {exc}")
                continue
            if resp.status_code in RETRYABLE_STATUS:
                last_error = BackendError(
                    503, f"backend '{route.backend}' returned {resp.status_code}"
                )
                continue
            if resp.status_code in (401, 403):
                # Our credentials are wrong, not the client's: do not leak a 401 to the caller.
                raise BackendError(502, f"backend '{route.backend}' rejected gateway credentials")
            if resp.status_code >= 400:
                raise BackendError(resp.status_code, resp.text[:500])
            return resp.json()
        raise last_error
