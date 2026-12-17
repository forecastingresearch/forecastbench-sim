#!/usr/bin/env bash
# `docker` inside the fbs-freeciv image, which is itself the freeciv-web container: the FreeCiv client reaches
# savegames with `docker exec freeciv-web ...` and `docker cp`, so run those here. Container-side commands run as
# user docker, so that what they create stays writable by the FreeCiv servers.
cmd="${1:-}"; shift || true
case "$cmd" in
  exec)
    while [ "$#" -gt 0 ] && [ "${1#-}" != "$1" ]; do shift; done
    shift  # container name
    if [ "$(id -u)" = "0" ]; then exec runuser -u docker -- "$@"; fi
    exec "$@"
    ;;
  cp)
    src="${1:?}"; dst="${2:?}"
    src="${src#*:}"; dst="${dst#*:}"
    cp "$src" "$dst" || exit 1
    if [ "$(id -u)" = "0" ]; then chown docker:docker "$dst" 2>/dev/null; chmod a+r "$dst" 2>/dev/null; fi
    exit 0
    ;;
  *)
    echo "docker shim: unsupported command: $cmd $*" >&2
    exit 1
    ;;
esac
