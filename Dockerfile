# syntax=docker/dockerfile:1.7
FROM python:3.13-slim AS builder
WORKDIR /build
COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt

FROM python:3.13-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 GATEWAY_CONFIG=/etc/gateway/gateway.yaml
RUN groupadd --gid 10001 app && useradd --uid 10001 --gid app --no-create-home --shell /usr/sbin/nologin app
WORKDIR /srv
COPY --from=builder /install /usr/local
COPY gateway ./gateway
USER 10001
EXPOSE 8000
ENTRYPOINT ["uvicorn", "--factory", "gateway.main:from_env", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
