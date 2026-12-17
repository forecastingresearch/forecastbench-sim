# fbs-freeciv: the fbs CLI plus the FreeCiv world, on the freeciv-web image (servers, proxy, web stack).
# Built by `fbs --env <env> deploy` with Cloud Build, from `git archive` of the commit (repo root as context).
FROM civrealm/freeciv-web:1.4

# Root throughout: Cloud Run sets no-new-privileges, so the image's start script cannot sudo up from user docker.
USER root
ENV HOME=/home/docker
RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends zstd xz-utils curl >/dev/null \
    && rm -rf /var/lib/apt/lists/*
# freeciv-web refuses to run as root: start publite2, hence every FreeCiv server, as user docker.
RUN sed -i 's#^sh run.sh) \&\& \\$#runuser -u docker -- env HOME=/home/docker sh run.sh) \&\& \\#' \
        /docker/scripts/start-freeciv-web.sh \
    && grep -q 'runuser -u docker' /docker/scripts/start-freeciv-web.sh \
    && rm -rf /var/lib/tomcat10/webapps/data/savegames/*
# The image's mysqld_safe pipes mysqld's log to syslog at daemon.error (50-mysqld_safe.cnf), which Cloud Run logs as
# ERROR: about 100 lines a task. Send it to a file instead; options read later override earlier ones.
RUN mkdir -p /var/log/mysql && chown mysql:mysql /var/log/mysql \
    && printf '%s\n' '[mysqld_safe]' 'skip_syslog' 'log_error = /var/log/mysql/error.log' \
        > /etc/mysql/mariadb.conf.d/99-fbs-log.cnf
COPY packages/fbsim-live/docker/freeciv-docker-shim.sh /usr/local/bin/docker

COPY --from=ghcr.io/astral-sh/uv:0.13.0 /uv /usr/local/bin/uv
ENV UV_PYTHON=3.13 UV_PYTHON_INSTALL_DIR=/opt/python UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy
WORKDIR /app
COPY pyproject.toml uv.lock ./
COPY packages/fbsim-core packages/fbsim-core
COPY packages/fbsim-benchmark packages/fbsim-benchmark
COPY packages/fbsim-live packages/fbsim-live
COPY worlds/freeciv worlds/freeciv
RUN uv sync --frozen --no-dev --package fbsim-live --extra freeciv && rm -rf /root/.cache/uv

# The client talks to the stack in this container; its packet log (DEBUG) fills the disk, which is memory here.
ENV CIVREALM_HOST_PORT=80 FBSIM_FC_LOG_LEVEL=WARNING

ARG FBS_COMMIT
ARG FBS_IMAGE
ENV FBS_COMMIT=${FBS_COMMIT} FBS_IMAGE=${FBS_IMAGE}

# The image's entrypoint starts the web stack, then runs its arguments. Its scripts find FreeCiv under $HOME, which
# a platform may override (Cloud Build sets /builder/home), so set it first. gen-freeciv-resolve only reads files and
# runs without the stack, which alone needs more memory than that job has.
RUN printf '%s\n' '#!/bin/sh' 'export HOME=/home/docker' \
      'for a in "$@"; do [ "$a" = gen-freeciv-resolve ] && exec "$@"; done' \
      'exec /docker/docker-entrypoint.sh "$@"' > /usr/local/bin/freeciv-entrypoint \
    && chmod 755 /usr/local/bin/freeciv-entrypoint
ENTRYPOINT ["/usr/local/bin/freeciv-entrypoint", "/app/.venv/bin/fbs"]
