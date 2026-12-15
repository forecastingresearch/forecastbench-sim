#!/usr/bin/env bash
# 1_new_run.sh RUN --seeds LO-HI [--players 5] [--barbarians DISABLED] [--fork-turn 60] [--horizons H,...]
#   [--replays N | --rng 5001-6000] [--natcond 0|1] [--flavor cpu3c] [--vcpu 32] [--cloud SECURE] [--arch-flavor cpu3c] [--arch-vcpu 8]
#   [--volume ID] [--volume-dc DC] [--force] [--base RUN [--do "SPEC ..."] [--unkept]]
# Step 1: create RUNS/RUN/ (RUNS: FBSIM_FREECIV_RUNS, else data/freeciv/pipeline/runs)
# with its run.env, an empty fleet_state/ and shell.sh, which a shell sources to export FBSIM_RUN and
# FBSIM_FREECIV_RUNS and set the runbook's shorthands (R, S, K, P, REPO). --flavor/--vcpu/--cloud are the
# anchor and worker pods, --arch-* the archive pod, --volume/--volume-dc its network volume (default: volume.txt).
# Replays per anchor = the rng range's size: --replays N is --rng 5001-<5000+N> (default 1,000).
# Horizons default to the paper's offsets from the fork turn (+30 ... +150); natcond defaults to 1 with two or more
# players. Refuses an existing run, anchor seeds that overlap another run's (world ids are seed<N>), and a checkout
# with uncommitted or untracked changes unless --force (run.env records the commit, and pods get the working tree).
# Intervention run: --base RUN takes that run's settings, rng range included (other options still override them) and copies its kept
# anchors in --seeds (no overlap check), so the next step is 4; --do lists run_fork.py modifications applied to every
# replay at the fork turn (FBSIM_DO, e.g. "gold_add:4:1000 tech:4:80"; "9405/tech:2:12" applies to anchor 9405 only);
# without --do the run repeats the base replays. --unkept also takes seeds the base played but did not keep (spares,
# replaced anchors): any seed in --seeds with a fork-turn save in its anchors_raw.
# With --base, --fork-turn may pick another turn of the base anchors (their per-turn saves); horizons then default to
# that turn's offsets unless --horizons is given. fleet/derive_do.py derives --do specs from the fork-turn save.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; REPO="$(cd "$HERE/../../../.." && pwd)"
RUNS="${FBSIM_FREECIV_RUNS:-$REPO/data/freeciv/pipeline/runs}"
RUN="${1:?usage: 1_new_run.sh RUN --seeds LO-HI [options]}"; shift
[[ "$RUN" =~ ^[A-Za-z0-9_-]+$ ]] || { echo "run name: letters, digits, _ and - only" >&2; exit 2; }
NP=5 BARB="" FORK=60 HZ="" RNG=5001-6000 NC="" SEEDS="" FORCE=0
FLAVOR=cpu3c VCPU=32 CLOUD=SECURE AFLAVOR=cpu3c AVCPU=8 VOLID="" VOLDC=""
VT="$REPO/data/freeciv/pipeline/volume.txt"
[ -f "$VT" ] && { VOLID="$(sed -n 's/^ID=//p' "$VT")"; VOLDC="$(sed -n 's/^DC=//p' "$VT")"; }
BASE="" DO="" UNKEPT=0
args=("$@"); for i in "${!args[@]}"; do [ "${args[$i]}" = --base ] && BASE="${args[$((i + 1))]:-}"; done
if [ -n "$BASE" ]; then
  BE="$RUNS/$BASE/run.env"; [ -f "$BE" ] || { echo "no base run $BASE ($BE)" >&2; exit 2; }
  bv() { sed -n "s/^$1=//p" "$BE"; }
  NP="$(bv FBSIM_N_PLAYERS)" BARB="$(bv FBSIM_BARBARIANS)" FORK="$(bv FBSIM_FORK_TURN)" HZ="$(bv FBSIM_HORIZONS)" NC=0
  RNG="$(bv FBSIM_RNG)"   # the arm replays the base's rng seeds unless --rng / --replays picks others
  FLAVOR="$(bv FBSIM_POD_FLAVOR)" VCPU="$(bv FBSIM_POD_VCPU)" CLOUD="$(bv FBSIM_POD_CLOUD)"
  AFLAVOR="$(bv FBSIM_ARCH_FLAVOR)" AVCPU="$(bv FBSIM_ARCH_VCPU)" VOLID="$(bv FBSIM_VOLUME_ID)" VOLDC="$(bv FBSIM_VOLUME_DC)"
  BASE_FORK="$FORK"
  for i in "${!args[@]}"; do [ "${args[$i]}" = --fork-turn ] && HZ=""; done   # recomputed below unless --horizons
fi
while [ $# -gt 0 ]; do case "$1" in
  --force) FORCE=1; shift; continue;;
  --unkept) UNKEPT=1; shift; continue;;
  --players) NP="$2";; --barbarians) BARB="$2";; --fork-turn) FORK="$2";; --horizons) HZ="$2";;
  --rng) RNG="$2";; --replays) RNG="5001-$((5000 + $2))";; --natcond) NC="$2";; --seeds) SEEDS="$2";;
  --flavor) FLAVOR="$2";; --vcpu) VCPU="$2";; --cloud) CLOUD="$2";; --arch-flavor) AFLAVOR="$2";; --arch-vcpu) AVCPU="$2";;
  --volume) VOLID="$2";; --volume-dc) VOLDC="$2";; --base) ;; --do) DO="$2";;
  *) echo "bad option $1" >&2; exit 2;; esac; shift 2; done
[ -z "$DO" ] || [ -n "$BASE" ] || { echo "--do needs --base" >&2; exit 2; }
[ "$UNKEPT" = 0 ] || [ -n "$BASE" ] || { echo "--unkept needs --base" >&2; exit 2; }
[ -n "$VOLID" ] && [ -n "$VOLDC" ] || { echo "no network volume: pass --volume ID --volume-dc DC (or fill $VT)" >&2; exit 2; }
[[ "$SEEDS" =~ ^[0-9]+-[0-9]+$ ]] || { echo "--seeds LO-HI is required (the anchor seeds this run may use)" >&2; exit 2; }
[[ "$RNG" =~ ^[0-9]+-[0-9]+$ ]] && [ "${RNG%-*}" -le "${RNG#*-}" ] || { echo "bad rng range $RNG (--rng LO-HI or --replays N)" >&2; exit 2; }
[ -n "$HZ" ] || HZ="$((FORK + 30)),$((FORK + 60)),$((FORK + 90)),$((FORK + 120)),$((FORK + 150))"
[ -n "$NC" ] || { [ "$NP" -gt 1 ] && NC=1 || NC=0; }
[ "${HZ%%,*}" -gt "$FORK" ] || { echo "horizons must come after the fork turn" >&2; exit 2; }
D="$RUNS/$RUN"; [ ! -e "$D" ] || { echo "$D exists" >&2; exit 1; }
DIRTY="$(git -C "$REPO" status --porcelain)"
if [ -n "$DIRTY" ] && [ "$FORCE" = 0 ]; then
  { echo "the checkout has uncommitted or untracked changes; commit them first or pass --force:"; echo "$DIRTY" | head -n 20; } >&2; exit 1
fi
COMMIT="$(git -C "$REPO" rev-parse --short HEAD)${DIRTY:+ with uncommitted changes (--force)}"
lo="${SEEDS%-*}"; hi="${SEEDS#*-}"
if [ -n "$BASE" ]; then
  for s in $(seq "$lo" "$hi"); do
    [ "$UNKEPT" = 1 ] || [ -d "$RUNS/$BASE/fleet_state/anchors/seed$s" ] \
      || { echo "seed $s is not a kept anchor of $BASE (--unkept takes it)" >&2; exit 1; }
    ls "$RUNS/$BASE/fleet_state/anchors_raw/seed$s/savegames/seed${s}_T${FORK}_"*.sav.xz > /dev/null 2>&1 \
      || { echo "seed $s of $BASE has no turn-$FORK save in anchors_raw" >&2; exit 1; }
  done
fi
for f in "$RUNS"/*/run.env; do
  [ -z "$BASE" ] || continue
  [ -f "$f" ] || continue
  s="$(sed -n 's/^FBSIM_SEEDS=//p' "$f")"; [ -n "$s" ] || continue
  if [ "$lo" -le "${s#*-}" ] && [ "${s%-*}" -le "$hi" ]; then echo "seeds $SEEDS overlap $s of $(basename "$(dirname "$f")")" >&2; exit 1; fi
done
mkdir -p "$D/fleet_state"
cat > "$D/run.env" <<EOF
# FreeCiv run $RUN, created $(date -u +%FT%TZ) at commit $COMMIT. Read by
# fleet/paths.sh, the pods (bringup.sh ships it) and runcfg.py. Change it only before the first anchor is played.
FBSIM_RUN=$RUN
FBSIM_N_PLAYERS=$NP
FBSIM_BARBARIANS=$BARB
FBSIM_FORK_TURN=$FORK
FBSIM_HORIZONS=$HZ
FBSIM_RNG=$RNG
FBSIM_NATCOND=$NC
FBSIM_SEEDS=$SEEDS
FBSIM_POD_FLAVOR=$FLAVOR
FBSIM_POD_VCPU=$VCPU
FBSIM_POD_CLOUD=$CLOUD
FBSIM_ARCH_FLAVOR=$AFLAVOR
FBSIM_ARCH_VCPU=$AVCPU
FBSIM_VOLUME_ID=$VOLID
FBSIM_VOLUME_DC=$VOLDC
EOF
if [ -n "$BASE" ]; then
  printf 'FBSIM_BASE_RUN=%s\nFBSIM_DO="%s"\n' "$BASE" "$DO" >> "$D/run.env"
  mkdir -p "$D/fleet_state/anchors_raw" "$D/fleet_state/anchors"
  for s in $(seq "$lo" "$hi"); do
    cp -R "$RUNS/$BASE/fleet_state/anchors_raw/seed$s" "$D/fleet_state/anchors_raw/"
    mkdir -p "$D/fleet_state/anchors/seed$s/savegames"
    rsync -a "$RUNS/$BASE/fleet_state/anchors_raw/seed$s/savegames/seed${s}_T${FORK}_"*.sav.xz "$D/fleet_state/anchors/seed$s/savegames/"
    st="$D/fleet_state/anchors_raw/seed$s/settings.txt"
    [ ! -f "$st" ] || { sed "s/^fork_turn=.*/fork_turn=$FORK/" "$st" > "$st.tmp" && mv -f "$st.tmp" "$st"; }   # no sed -i: BSD and GNU differ
  done
  echo "$(date -u +%FT%TZ) kept anchors $SEEDS of base run $BASE (turn-$FORK saves; base fork turn $BASE_FORK)$([ "$UNKEPT" = 0 ] || echo "; --unkept")" >> "$D/fleet_state/ANCHORS.txt"
fi
cat > "$D/shell.sh" <<EOF
# source this file to work on run $RUN: FBSIM_RUN for the fleet and Python scripts, and the runbook's shorthands.
export FBSIM_RUN=$RUN
REPO="$REPO"
P="\$REPO/worlds/freeciv/pipeline"
R="$D"
S="\$R/fleet_state"
K="\$REPO/credentials/freeciv"
export FBSIM_FREECIV_RUNS="$RUNS"
EOF
echo "created $D"; cat "$D/run.env"
echo
if [ -n "$BASE" ]; then echo "next: ./4_start_fleet.sh $RUN N_WORKERS   (anchors copied from $BASE)"
else echo "next: ./2_anchors.sh $RUN   (for manual commands: source $D/shell.sh)"; fi
