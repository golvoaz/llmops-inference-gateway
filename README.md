# llmops-inference-gateway

Platform component for teams that want to use LLMs: an **OpenAI-compatible gateway** in front
of self-hosted models (Ollama/vLLM on Kubernetes) and cloud models (Azure OpenAI). It
centralises what every team would otherwise rebuild: authentication, model allow-lists, rate
and token limits, retries and **fallback**, **token and cost metrics per team**, tracing with
GenAI semantic conventions, privacy-safe logging, and a **golden-set evaluation** in CI.

![Output of the checks in llmops-inference-gateway](docs/images/demo.png)

*Every push asks a real small model five questions through the gateway. It fails one, and the gate allows that. From the CI log, shortened.*

## Architecture

```mermaid
flowchart LR
    T1[team A app] & T2[team B app] -- "OpenAI API<br/>model: chat-small" --> G
    subgraph K8s["namespace llm (PSA restricted)"]
        G["llm-gateway<br/>auth · quotas · routing<br/>metrics · traces"]
        O["Ollama / vLLM<br/>NetworkPolicy: only from gateway"]
        J[model-pull Job]
    end
    G -- primary --> O
    G -. fallback on 5xx/timeout .-> AZ[(Azure OpenAI)]
    J --> O
    G --> P[(Prometheus)] & OT[(OTel Collector)]
```

## Features and where they are tested

| Feature | Test |
|---|---|
| API keys stored as SHA-256 only, constant-time comparison | `test_requires_api_key` |
| Model aliases mapped to backend models, per-client allow-list | `test_alias_is_mapped_to_backend_model`, `test_model_allow_list` |
| Retry with backoff, then fallback on 5xx/timeout, **no** fallback on 4xx | `test_fallback_on_backend_outage`, `test_no_fallback_on_client_error` |
| Backend credential errors surface as 502, not as the caller's 401 | `test_backend_auth_failure_is_not_leaked_as_401` |
| Requests/minute (token bucket) and tokens/minute (sliding window), `Retry-After` | `test_rate_limit_…`, `test_token_budget` |
| Token and estimated cost metrics per client and model | `test_usage_and_cost_metrics` |
| Prompts not logged unless explicitly enabled | `test_prompts_are_not_logged_by_default` |
| Config references validated at startup | `test_config_validation` |

## Quick start

```bash
docker compose up -d
docker compose exec ollama ollama pull qwen2.5:0.5b
curl -s localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer dev-only-key-team-a" -H 'content-type: application/json' \
  -d '{"model":"chat-small","messages":[{"role":"user","content":"Say hello"}]}' | jq .
curl -s localhost:8000/metrics | grep gateway_tokens
```

Kubernetes: `kustomize build deploy/kustomize/overlays/dev | kubectl apply -f -`
(or the `gpu` overlay on a GPU node pool).

## Design decisions

**A gateway instead of direct backend access.** Without it every team holds its own provider
key, nobody knows which team spends how many tokens, and switching a model means changing every
client. With aliases, swapping `qwen2.5` for another model or moving traffic to the cloud is a
config change reviewed in one place. The NetworkPolicy makes the gateway the only path to the
model server, so quotas and accounting cannot be bypassed. Existing products (LiteLLM, Envoy AI
Gateway) cover more providers; building a small one here makes the responsibilities explicit
and testable. In a real platform, adopting LiteLLM or Envoy AI Gateway would be a reasonable
alternative.

**Fallback only for availability failures.** A 400 (bad request, context too long) would fail
on the fallback model as well and double the cost; a 503 or a timeout is exactly the case where
another backend helps. The response header `X-Gateway-Model` shows which alias actually
answered, because fallback models can behave differently.

**Readiness does not depend on the model backend.** If the GPU node is slow, removing all
gateway pods from the Service would turn a degraded model into a total outage and also disable
the fallback path.

**Two limits, because requests are not equal.** A token bucket limits request rate; the token
budget limits actual load, since one long prompt can cost as much as a hundred short ones.
Tokens are only known after the response, so one large request can overshoot once; the next
one is rejected.

**Evaluation as a regression test, not as a benchmark.** The golden set (`eval/golden.yaml`)
checks what applications rely on: correct arithmetic, a JSON-only answer, short answers, not
leaking a secret from the system prompt. It runs nightly against a real model on CPU and fails
below an 80 % pass rate. It catches a model or prompt-template change that breaks consumers; it
does not claim to measure model quality.

**Privacy by default.** Prompts can contain personal data. Logs contain client, model, token
counts and latency, never message content, unless `log_prompts` is enabled deliberately.

## Limitations

- No streaming (`stream: true` is rejected explicitly); streaming needs SSE passthrough and
  token counting from the stream.
- Limits are per replica (in memory). Exact global quotas need a shared store such as Redis.
- Static API keys in config. In a company setting, clients would authenticate with Entra ID
  tokens (see [`workload-identity-zero-secrets`](https://github.com/devdatapl/workload-identity-zero-secrets)) and the
  gateway would call Azure OpenAI with its own managed identity instead of a key.
- Ollama is a dev/CPU backend. For production throughput vLLM with continuous batching on GPU
  nodes would replace it behind the same API.
