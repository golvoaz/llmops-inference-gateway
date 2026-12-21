"""LLM inference gateway: one OpenAI-compatible endpoint in front of many model backends.

Responsibilities that every team would otherwise rebuild: authentication, model
allow-lists, rate and token limits, retries/fallback, usage and cost metrics,
tracing with GenAI semantic conventions, and privacy-safe logging.
"""

import hashlib
import hmac
import json
import logging
import os
import time
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Header, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from opentelemetry import trace
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

from .config import Client, GatewayConfig, load_config
from .limits import TokenBucket, TokenBudget
from .router import BackendError, Router
from .telemetry import setup_tracing

log = logging.getLogger("llm_gateway")
tracer = trace.get_tracer("llm-gateway")

REQUESTS = Counter("gateway_requests_total", "Chat requests", ["client", "model", "status"])
LATENCY = Histogram(
    "gateway_request_duration_seconds",
    "End-to-end latency of chat requests",
    ["model"],
    buckets=(0.1, 0.25, 0.5, 1, 2, 4, 8, 15, 30, 60),
)
TOKENS = Counter("gateway_tokens_total", "LLM tokens", ["client", "model", "direction"])
COST = Counter(
    "gateway_estimated_cost_total", "Estimated cost from configured prices", ["client", "model"]
)
FALLBACKS = Counter(
    "gateway_fallbacks_total", "Requests served by a fallback model", ["from_model", "to_model"]
)
REJECTED = Counter(
    "gateway_rejected_total", "Requests rejected by the gateway", ["client", "reason"]
)


def _digest(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def create_app(config: GatewayConfig, transport: httpx.AsyncBaseTransport | None = None) -> FastAPI:
    router = Router(config, transport=transport)
    buckets = {c.id: TokenBucket(c.requests_per_minute) for c in config.clients}
    budgets = {c.id: TokenBudget(c.tokens_per_minute) for c in config.clients}

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        yield
        await router.close()

    app = FastAPI(title="llm-gateway", lifespan=lifespan)

    def authenticate(authorization: str | None) -> Client:
        if not authorization or not authorization.startswith("Bearer "):
            raise HTTPException(401, "missing bearer token")
        digest = _digest(authorization.removeprefix("Bearer ").strip())
        for client in config.clients:
            # constant-time comparison against every client, no early timing signal
            if hmac.compare_digest(digest, client.key_sha256):
                return client
        raise HTTPException(401, "invalid API key")

    @app.get("/healthz", include_in_schema=False)
    def healthz():
        return {"status": "ok"}

    @app.get("/readyz", include_in_schema=False)
    def readyz():
        # Readiness does not depend on model backends: a slow GPU node should
        # trigger fallback and alerts, not remove every gateway pod from service.
        return {"status": "ready"}

    @app.get("/metrics", include_in_schema=False)
    def metrics():
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.get("/v1/models")
    def list_models(authorization: str | None = Header(default=None)):
        client = authenticate(authorization)
        return {
            "object": "list",
            "data": [{"id": m, "object": "model"} for m in client.allowed_models],
        }

    @app.post("/v1/chat/completions")
    async def chat(request: Request, authorization: str | None = Header(default=None)):
        client = authenticate(authorization)
        payload = await request.json()
        alias = payload.get("model")

        if alias not in client.allowed_models:
            REJECTED.labels(client.id, "model_not_allowed").inc()
            raise HTTPException(403, f"model '{alias}' is not allowed for this client")
        if payload.get("stream"):
            REJECTED.labels(client.id, "stream_unsupported").inc()
            raise HTTPException(400, "streaming is not supported by this gateway version")

        allowed, retry_after = buckets[client.id].acquire()
        if not allowed:
            REJECTED.labels(client.id, "rate_limit").inc()
            return JSONResponse(
                {"detail": "rate limit exceeded"},
                status_code=429,
                headers={"Retry-After": str(max(1, round(retry_after)))},
            )
        if budgets[client.id].exhausted():
            REJECTED.labels(client.id, "token_budget").inc()
            return JSONResponse(
                {"detail": "token budget for this minute exhausted"},
                status_code=429,
                headers={"Retry-After": "60"},
            )

        start = time.perf_counter()
        with tracer.start_as_current_span(f"chat {alias}") as span:
            span.set_attribute("gen_ai.operation.name", "chat")
            span.set_attribute("gen_ai.request.model", alias)
            span.set_attribute("gateway.client", client.id)
            try:
                result = await router.chat(alias, payload)
            except BackendError as err:
                REQUESTS.labels(client.id, alias, str(err.status_code)).inc()
                span.set_attribute("error.type", str(err.status_code))
                log.warning(
                    json.dumps(
                        {
                            "msg": "backend error",
                            "client": client.id,
                            "model": alias,
                            "status": err.status_code,
                        }
                    )
                )
                raise HTTPException(err.status_code, err.detail) from err

            usage = result.body.get("usage") or {}
            prompt_tokens = int(usage.get("prompt_tokens", 0))
            completion_tokens = int(usage.get("completion_tokens", 0))
            route = config.models[result.alias]

            span.set_attribute("gen_ai.response.model", str(result.body.get("model", route.model)))
            span.set_attribute("gen_ai.usage.input_tokens", prompt_tokens)
            span.set_attribute("gen_ai.usage.output_tokens", completion_tokens)

        duration = time.perf_counter() - start
        budgets[client.id].add(prompt_tokens + completion_tokens)
        REQUESTS.labels(client.id, result.alias, "200").inc()
        LATENCY.labels(result.alias).observe(duration)
        TOKENS.labels(client.id, result.alias, "input").inc(prompt_tokens)
        TOKENS.labels(client.id, result.alias, "output").inc(completion_tokens)
        COST.labels(client.id, result.alias).inc(
            prompt_tokens / 1000 * route.price_per_1k_input
            + completion_tokens / 1000 * route.price_per_1k_output
        )
        if result.fallback_from:
            FALLBACKS.labels(result.fallback_from, result.alias).inc()

        record = {
            "client": client.id,
            "model": result.alias,
            "backend": result.backend,
            "input_tokens": prompt_tokens,
            "output_tokens": completion_tokens,
            "duration_ms": round(duration * 1000),
        }
        if config.log_prompts:
            record["messages"] = payload.get("messages")
        log.info(json.dumps({"msg": "chat completion", **record}, default=str))

        return JSONResponse(
            result.body,
            headers={"X-Gateway-Model": result.alias, "X-Gateway-Backend": result.backend},
        )

    return app


def from_env() -> FastAPI:  # pragma: no cover - process entrypoint
    """uvicorn --factory gateway.main:from_env"""
    logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), format="%(message)s")
    setup_tracing()
    return create_app(load_config(os.getenv("GATEWAY_CONFIG", "config/gateway.yaml")))
