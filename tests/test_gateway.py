import hashlib

import httpx
import pytest
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY
from pydantic import ValidationError

from gateway.config import GatewayConfig
from gateway.main import create_app

KEY_A = "test-key-team-a"
KEY_B = "test-key-team-b"


def sha(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def make_config(**overrides) -> GatewayConfig:
    raw = {
        "backends": {
            "primary": {"base_url": "http://primary/v1", "max_retries": 1},
            "secondary": {"base_url": "http://secondary/v1", "max_retries": 0},
        },
        "models": {
            "chat-small": {
                "backend": "primary",
                "model": "qwen2.5:0.5b",
                "fallback": "chat-backup",
                "price_per_1k_input": 0.5,
                "price_per_1k_output": 1.5,
            },
            "chat-backup": {"backend": "secondary", "model": "backup-model"},
            "chat-nofallback": {"backend": "primary", "model": "x"},
        },
        "clients": [
            {
                "id": "team-a",
                "key_sha256": sha(KEY_A),
                "allowed_models": ["chat-small", "chat-nofallback"],
                "requests_per_minute": 100,
                "tokens_per_minute": 10_000,
            },
            {
                "id": "team-b",
                "key_sha256": sha(KEY_B),
                "allowed_models": ["chat-backup"],
                "requests_per_minute": 2,
            },
        ],
    }
    raw.update(overrides)
    return GatewayConfig.model_validate(raw)


class FakeBackends:
    """httpx transport that plays both model backends."""

    def __init__(self):
        self.primary_status = 200
        self.calls: list[tuple[str, dict]] = []
        self.usage = {"prompt_tokens": 12, "completion_tokens": 30}

    def handler(self, request: httpx.Request) -> httpx.Response:
        import json

        body = json.loads(request.content)
        self.calls.append((request.url.host, body))
        if request.url.host == "primary" and self.primary_status != 200:
            return httpx.Response(self.primary_status, text="overloaded")
        return httpx.Response(
            200,
            json={
                "id": "cmpl-1",
                "model": body["model"],
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "hello"}}],
                "usage": self.usage,
            },
        )


@pytest.fixture
def backends():
    return FakeBackends()


@pytest.fixture
def client(backends):
    app = create_app(make_config(), transport=httpx.MockTransport(backends.handler))
    with TestClient(app) as c:
        yield c


def chat(client, key=KEY_A, model="chat-small", **extra):
    return client.post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {key}"},
        json={"model": model, "messages": [{"role": "user", "content": "hi"}], **extra},
    )


def test_requires_api_key(client):
    assert client.post("/v1/chat/completions", json={"model": "chat-small"}).status_code == 401
    assert chat(client, key="wrong").status_code == 401


def test_model_allow_list(client):
    assert chat(client, model="chat-backup").status_code == 403


def test_alias_is_mapped_to_backend_model(client, backends):
    resp = chat(client)
    assert resp.status_code == 200
    assert resp.json()["choices"][0]["message"]["content"] == "hello"
    assert resp.headers["X-Gateway-Model"] == "chat-small"
    host, body = backends.calls[0]
    assert host == "primary" and body["model"] == "qwen2.5:0.5b"


def test_fallback_on_backend_outage(client, backends):
    backends.primary_status = 503
    resp = chat(client)
    assert resp.status_code == 200
    assert resp.headers["X-Gateway-Model"] == "chat-backup"
    # 1 try + 1 retry on primary, then the fallback
    assert [h for h, _ in backends.calls] == ["primary", "primary", "secondary"]


def test_no_fallback_on_client_error(client, backends):
    backends.primary_status = 400
    assert chat(client).status_code == 400
    assert [h for h, _ in backends.calls] == ["primary"]


def test_outage_without_fallback_is_a_gateway_error(client, backends):
    backends.primary_status = 503
    assert chat(client, model="chat-nofallback").status_code == 503


def test_backend_auth_failure_is_not_leaked_as_401(client, backends):
    backends.primary_status = 401
    assert chat(client, model="chat-nofallback").status_code == 502


def test_rate_limit_returns_429_with_retry_after(client):
    assert chat(client, key=KEY_B, model="chat-backup").status_code == 200
    assert chat(client, key=KEY_B, model="chat-backup").status_code == 200
    resp = chat(client, key=KEY_B, model="chat-backup")
    assert resp.status_code == 429
    assert int(resp.headers["Retry-After"]) >= 1


def test_token_budget(client, backends):
    backends.usage = {"prompt_tokens": 6000, "completion_tokens": 5000}
    assert chat(client).status_code == 200  # overshoots the 10k budget once
    resp = chat(client)
    assert resp.status_code == 429
    assert "budget" in resp.json()["detail"]


def test_streaming_is_rejected_explicitly(client):
    assert chat(client, stream=True).status_code == 400


def test_usage_and_cost_metrics(client):
    # Counters are process-global, so compare deltas instead of absolute values.
    def sample(name, **labels):
        return REGISTRY.get_sample_value(name, labels) or 0.0

    base = {"client": "team-a", "model": "chat-small"}
    before_in = sample("gateway_tokens_total", direction="input", **base)
    before_out = sample("gateway_tokens_total", direction="output", **base)
    before_cost = sample("gateway_estimated_cost_total", **base)

    assert chat(client).status_code == 200

    assert sample("gateway_tokens_total", direction="input", **base) - before_in == 12
    assert sample("gateway_tokens_total", direction="output", **base) - before_out == 30
    # 12/1000 * 0.5 + 30/1000 * 1.5 = 0.051
    assert sample("gateway_estimated_cost_total", **base) - before_cost == pytest.approx(0.051)


def test_models_endpoint_lists_only_allowed_aliases(client):
    resp = client.get("/v1/models", headers={"Authorization": f"Bearer {KEY_B}"})
    assert [m["id"] for m in resp.json()["data"]] == ["chat-backup"]


@pytest.mark.parametrize(
    "models, message",
    [
        ({"m": {"backend": "nope", "model": "x"}}, "unknown backend"),
        ({"m": {"backend": "primary", "model": "x", "fallback": "m"}}, "itself"),
        ({"m": {"backend": "primary", "model": "x", "fallback": "ghost"}}, "unknown model"),
    ],
)
def test_config_validation(models, message):
    with pytest.raises(ValidationError, match=message):
        make_config(models=models, clients=[])


def test_prompts_are_not_logged_by_default(client, caplog):
    caplog.set_level("INFO")
    client.post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {KEY_A}"},
        json={"model": "chat-small", "messages": [{"role": "user", "content": "my IBAN is DE00"}]},
    )
    assert "IBAN" not in caplog.text
    assert "chat completion" in caplog.text
