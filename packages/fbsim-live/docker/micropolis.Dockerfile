# fbs-micropolis: the fbs CLI plus the Micropolis world and its engine (Node, pnpm, prebuilt WASM).
# Built by `fbs --env <env> deploy` with Cloud Build, from `git archive` of the commit (repo root as context).
FROM node:22-bookworm-slim AS node

FROM python:3.13-slim-bookworm

COPY --from=node /usr/local/bin/node /usr/local/bin/node
COPY --from=node /usr/local/lib/node_modules /usr/local/lib/node_modules
RUN ln -s ../lib/node_modules/corepack/dist/corepack.js /usr/local/bin/corepack \
    && ln -s ../lib/node_modules/npm/bin/npm-cli.js /usr/local/bin/npm \
    && corepack enable pnpm
COPY --from=ghcr.io/astral-sh/uv:0.13.0 /uv /usr/local/bin/uv
ENV UV_PYTHON_DOWNLOADS=never UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy COREPACK_ENABLE_DOWNLOAD_PROMPT=0

WORKDIR /app
# The workspace's manifests first, so the pnpm install layer is rebuilt only when they change.
COPY worlds/micropolis/MicropolisCore/package.json worlds/micropolis/MicropolisCore/pnpm-lock.yaml worlds/micropolis/MicropolisCore/pnpm-workspace.yaml worlds/micropolis/MicropolisCore/
COPY worlds/micropolis/MicropolisCore/apps/micropolis/package.json worlds/micropolis/MicropolisCore/apps/micropolis/
COPY worlds/micropolis/MicropolisCore/apps/vitamoospace/package.json worlds/micropolis/MicropolisCore/apps/vitamoospace/
COPY worlds/micropolis/MicropolisCore/packages/micropolis-engine/package.json worlds/micropolis/MicropolisCore/packages/micropolis-engine/
COPY worlds/micropolis/MicropolisCore/packages/mooshow/package.json worlds/micropolis/MicropolisCore/packages/mooshow/
COPY worlds/micropolis/MicropolisCore/packages/render-core/package.json worlds/micropolis/MicropolisCore/packages/render-core/
COPY worlds/micropolis/MicropolisCore/packages/sims-io/package.json worlds/micropolis/MicropolisCore/packages/sims-io/
COPY worlds/micropolis/MicropolisCore/packages/tile-renderer/package.json worlds/micropolis/MicropolisCore/packages/tile-renderer/
COPY worlds/micropolis/MicropolisCore/packages/vitamoo/package.json worlds/micropolis/MicropolisCore/packages/vitamoo/
RUN cd worlds/micropolis/MicropolisCore && pnpm install --frozen-lockfile

COPY pyproject.toml uv.lock ./
COPY packages/fbsim-core packages/fbsim-core
COPY packages/fbsim-benchmark packages/fbsim-benchmark
COPY packages/fbsim-live packages/fbsim-live
COPY worlds/micropolis worlds/micropolis
RUN uv sync --frozen --no-dev --package fbsim-live --extra micropolis

ARG FBS_COMMIT
ARG FBS_IMAGE
ENV FBS_COMMIT=${FBS_COMMIT} FBS_IMAGE=${FBS_IMAGE}

ENTRYPOINT ["/app/.venv/bin/fbs"]
