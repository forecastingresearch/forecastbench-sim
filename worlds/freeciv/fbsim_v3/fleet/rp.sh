#!/usr/bin/env bash
# rp.sh — minimal RunPod REST v2 helper for the fleet scripts, acting on the run in FBSIM_RUN.
#   rp.sh create NAME FLAVOR VCPU CLOUD [--dc DC] [--volume ID] [--deadman H] [--disk GB] [--start FILE]
#     (the pod is named fbsim3-<run>-NAME unless NAME already carries that prefix)
#   rp.sh list | get ID | addr ID | ssh ID [CMD...] | delete ID | ledger
# Ledger: $STATE/pods.tsv (created_at, id, name, flavor, vcpu, cloud, dc, cost, status)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
. "$HERE/paths.sh"
mkdir -p "$STATE"
LEDGER="$STATE/pods.tsv"
API="https://api.runpod.io/v2"
KEY="${RUNPOD_API_KEY:-}"
[ -n "$KEY" ] || [ ! -f "$CRED/.env" ] || KEY="$(sed -n 's/^RUNPOD_API_KEY=//p' "$CRED/.env" | tail -n1 | tr -d "\"'")"
PUBKEY="$(cat "$SSHKEY.pub")"
IMAGE="civrealm/freeciv-web:1.4"
[ -n "$KEY" ] || { echo "no RUNPOD_API_KEY (export it or put it in credentials/.env)" >&2; exit 1; }

HTTP=""
rp() { # rp METHOD PATH [JSON]  -> body on stdout, HTTP set
  local m="$1" p="$2" body="${3:-}" out
  if [ -n "$body" ]; then
    out="$(curl -sS -m 120 -X "$m" "$API$p" -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' -d "$body" -w $'\n%{http_code}' || echo $'\n000')"
  else
    out="$(curl -sS -m 60 -X "$m" "$API$p" -H "Authorization: Bearer $KEY" -w $'\n%{http_code}' || echo $'\n000')"
  fi
  HTTP="$(printf '%s' "$out" | tail -n1)"; echo "$HTTP" > "$STATE/.http"; printf '%s\n' "$out" | sed '$d'
}
http() { cat "$STATE/.http" 2>/dev/null; }

cmd_create() {
  local NAME="$1" FLAVOR="$2" VCPU="$3" CLOUD="$4"; shift 4
  case "$NAME" in "$POD_PREFIX"*) ;; *) NAME="$POD_PREFIX$NAME";; esac
  local DC="" VOL="" DEADMAN=18 DISK=40 STARTF="$HERE/start_cmd.sh"
  while [ $# -gt 0 ]; do case "$1" in
    --dc) DC="$2"; shift 2;; --volume) VOL="$2"; shift 2;; --deadman) DEADMAN="$2"; shift 2;;
    --disk) DISK="$2"; shift 2;; --start) STARTF="$2"; shift 2;; *) echo "bad opt $1" >&2; exit 2;; esac; done
  local SCRIPT; SCRIPT="$(cat "$STARTF")"
  local payload
  payload="$(NAME="$NAME" IMAGE="$IMAGE" FLAVOR="$FLAVOR" VCPU="$VCPU" CLOUD="$CLOUD" DC="$DC" VOL="$VOL" \
             DEADMAN="$DEADMAN" DISK="$DISK" PUBKEY="$PUBKEY" SCRIPT="$SCRIPT" python3 - <<'PY'
import json, os
e = os.environ
d = {"name": e["NAME"], "image": e["IMAGE"], "cpu": {"id": e["FLAVOR"], "vcpuCount": int(e["VCPU"])},
     "cloud": e["CLOUD"], "disk": int(e["DISK"]), "ports": ["22/tcp"],
     "env": {"PUBLIC_KEY": e["PUBKEY"], "DEADMAN_HOURS": e["DEADMAN"]},
     "cmd": ["bash", "-c", e["SCRIPT"]]}
if e["DC"]: d["dataCenterIds"] = [e["DC"]]
if e["VOL"]: d["mounts"] = {"network": [{"volumeId": e["VOL"], "path": "/vol"}]}
print(json.dumps(d))
PY
)"
  local body; body="$(rp POST /pods "$payload")"; HTTP="$(http)"
  if [ "${HTTP#2}" = "$HTTP" ]; then echo "CREATE FAILED http $HTTP: $(printf '%s' "$body" | tr -d '\n' | cut -c1-300)"; return 1; fi
  local id cost dc
  id="$(printf '%s' "$body" | python3 -c 'import json,sys; print(json.load(sys.stdin).get("id",""))')"
  cost="$(printf '%s' "$body" | python3 -c 'import json,sys; print(json.load(sys.stdin).get("cost",""))')"
  dc="$(printf '%s' "$body" | python3 -c 'import json,sys; print(json.load(sys.stdin).get("dataCenterId") or "")')"
  [ -f "$LEDGER" ] || printf '# created_at\tid\tname\tflavor\tvcpu\tcloud\tdc\tcost\tstatus\n' > "$LEDGER"
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\tcreated\n' "$(date -u +%FT%TZ)" "$id" "$NAME" "$FLAVOR" "$VCPU" "$CLOUD" "$dc" "$cost" >> "$LEDGER"
  echo "CREATED $id $NAME ${FLAVOR}x${VCPU} $CLOUD dc=$dc \$$cost/h"
}

cmd_get() { rp GET "/pods/$1"; echo; }

cmd_addr() { # -> "IP PORT" or empty; cached in $STATE/addr_cache.tsv (used when the API is down)
  local id="$1" a
  a="$(rp GET "/pods/$id" 2>/dev/null | python3 -c '
import json,sys
try:
    d=json.load(sys.stdin); s=(d.get("ssh") or {}).get("direct") or {}
    ip, p = s.get("host") or "", s.get("port") or ""
    if not (ip and p):   # the live port list, when the ssh block is not filled in yet
        for r in (d.get("runtime") or {}).get("ports") or []:
            if r.get("private") == 22 and r.get("public") and r.get("ip"): ip, p = r["ip"], r["public"]
    if d.get("status") == "RUNNING" and ip and p: print(ip,p)
except Exception: pass
' 2>/dev/null)"
  if [ -n "$a" ]; then
    local tmp; tmp="$(mktemp "$STATE/.addr_cache.XXXXXX")"   # own temp file: parallel callers raced on a shared one
    { grep -v "^$id	" "$STATE/addr_cache.tsv" 2>/dev/null; printf '%s\t%s\n' "$id" "$a"; } > "$tmp" && mv "$tmp" "$STATE/addr_cache.tsv" || rm -f "$tmp"
    echo "$a"
  else
    grep "^$id	" "$STATE/addr_cache.tsv" 2>/dev/null | cut -f2
  fi
}

cmd_ssh() {
  local id="$1"; shift
  local a; a="$(cmd_addr "$id")"; [ -n "$a" ] || { echo "no address yet for $id" >&2; return 1; }
  local ip port; read -r ip port <<<"$a"
  exec ssh -i "$SSHKEY" -p "$port" -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
       -o ConnectTimeout=15 -o ServerAliveInterval=15 -o ServerAliveCountMax=6 -o BatchMode=yes -o LogLevel=ERROR "root@$ip" "$@"
}

cmd_list() { rp GET "/pods?limit=1000" | python3 "$HERE/../draw/rp_list.py"; }

cmd_delete() {
  local id="$1" body
  body="$(rp DELETE "/pods/$id")"; echo "DELETE $id -> http $(http)"
  sleep 4
  local st; st="$(rp GET "/pods/$id" | python3 -c 'import json,sys
try: print(json.load(sys.stdin).get("status",""))
except Exception: pass' 2>/dev/null)"
  if [ "$(http)" = 200 ] && [ "$st" != TERMINATED ]; then echo "STILL PRESENT $id ($st)"; return 1; fi
  echo "gone $id"
  [ -f "$LEDGER" ] && { awk -F'\t' -v OFS='\t' -v id="$id" '$2==id{$9="deleted"}1' "$LEDGER" > "$LEDGER.tmp" && mv "$LEDGER.tmp" "$LEDGER"; }
  return 0
}

case "${1:-}" in
  create) shift; cmd_create "$@";;
  get) cmd_get "$2";;
  addr) cmd_addr "$2";;
  ssh) shift; cmd_ssh "$@";;
  list) cmd_list;;
  delete) cmd_delete "$2";;
  ledger) cat "$LEDGER";;
  rebuild-ledger) printf '# created_at\tid\tname\tflavor\tvcpu\tcloud\tdc\tcost\tstatus\n' > "$LEDGER"
     rp GET "/pods?limit=1000" | python3 -c '
import json,sys
d=json.load(sys.stdin).get("pods",[])
for p in sorted(d,key=lambda p:p.get("createdAt","")):
    if p.get("status") in ("EXITED","ERROR","TERMINATED") or not str(p.get("name","")).startswith(sys.argv[1]): continue
    c=p.get("cpu") or {}
    print("\t".join([p.get("createdAt","")[:19].replace(" ","T")+"Z",p["id"],p.get("name",""),c.get("id",""),str(c.get("vcpuCount","")),p.get("cloud","?"),p.get("dataCenterId") or "",str(p.get("cost","")),"created"]))' "$POD_PREFIX" >> "$LEDGER"; cat "$LEDGER";;
  *) sed -n 2,5p "$0"; exit 2;;
esac
