"""Gateway configuration: backends, model aliases and clients.

Clients only ever see model *aliases* ("chat-small"). Which backend and which
concrete model serve an alias is platform configuration, so a model can be
swapped or moved to another backend without any client change.
"""

from pathlib import Path

import yaml
from pydantic import BaseModel, Field, model_validator


class Backend(BaseModel):
    base_url: str
    timeout_seconds: float = 60.0
    max_retries: int = Field(default=1, ge=0, le=5)
    # Name of an env var holding the API key. Never the key itself.
    api_key_env: str | None = None


class ModelRoute(BaseModel):
    backend: str
    model: str
    fallback: str | None = None
    # Used for cost attribution per client (currency units per 1k tokens).
    price_per_1k_input: float = 0.0
    price_per_1k_output: float = 0.0


class Client(BaseModel):
    id: str
    # SHA-256 of the API key: the config never contains usable credentials.
    key_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    allowed_models: list[str]
    requests_per_minute: int = Field(default=60, gt=0)
    tokens_per_minute: int = Field(default=50_000, gt=0)


class GatewayConfig(BaseModel):
    backends: dict[str, Backend]
    models: dict[str, ModelRoute]
    clients: list[Client]
    # Prompts can contain personal data. Off by default (GDPR, data minimisation).
    log_prompts: bool = False

    @model_validator(mode="after")
    def check_references(self) -> "GatewayConfig":
        for alias, route in self.models.items():
            if route.backend not in self.backends:
                raise ValueError(f"model '{alias}' uses unknown backend '{route.backend}'")
            if route.fallback is not None:
                if route.fallback == alias:
                    raise ValueError(f"model '{alias}' cannot fall back to itself")
                if route.fallback not in self.models:
                    raise ValueError(
                        f"model '{alias}' falls back to unknown model '{route.fallback}'"
                    )
        ids = [c.id for c in self.clients]
        if len(ids) != len(set(ids)):
            raise ValueError("client ids must be unique")
        for client in self.clients:
            unknown = set(client.allowed_models) - set(self.models)
            if unknown:
                raise ValueError(f"client '{client.id}' allows unknown models {sorted(unknown)}")
        return self


def load_config(path: str | Path) -> GatewayConfig:
    with open(path, encoding="utf-8") as fh:
        return GatewayConfig.model_validate(yaml.safe_load(fh))
