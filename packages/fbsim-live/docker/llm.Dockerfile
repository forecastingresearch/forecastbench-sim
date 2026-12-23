# fbs-llm: the fbs CLI plus fbsim-llm, which calls the models (forecast-llm).
# Built by `fbs --env <env> deploy` with Cloud Build, from `git archive` of the commit (repo root as context).
FROM python:3.13-slim

# uv fetches fri-utils from its git repository.
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.13.0 /uv /usr/local/bin/uv
ENV UV_PYTHON_DOWNLOADS=never UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy

WORKDIR /app
COPY pyproject.toml uv.lock ./
COPY packages/fbsim-core packages/fbsim-core
COPY packages/fbsim-benchmark packages/fbsim-benchmark
COPY packages/fbsim-live packages/fbsim-live
COPY packages/fbsim-llm packages/fbsim-llm
# fbsim_core.local recognizes a checkout by packages/fbsim-core and worlds/.
RUN mkdir worlds && uv sync --frozen --no-dev --package fbsim-live --extra llm

ARG FBS_COMMIT
ARG FBS_IMAGE
ENV FBS_COMMIT=${FBS_COMMIT} FBS_IMAGE=${FBS_IMAGE}

ENTRYPOINT ["/app/.venv/bin/fbs"]
