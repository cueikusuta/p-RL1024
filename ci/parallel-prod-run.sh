#!/usr/bin/env bash
set -Eeuo pipefail
umask 077
safe="$(mktemp -d "${RUNNER_TEMP:?}/league18.XXXXXXXX")"
phase=setup
trap 'code=$?; if (( code != 0 )); then printf "Hosted league failed during %s. No private data emitted.\n" "$phase" >&4; fi; rm -rf -- "$safe"' EXIT
token="${HANDOFF_TOKEN:?}"; unset HANDOFF_TOKEN
exec 3>&1 4>&2
trap 'printf "Hosted stage %s failed at script line %s.\n" "$phase" "$LINENO" >&4' ERR
exec >"$safe/private.log" 2>&1
relay_pid=''
sim_pid=''
clean() {
  for pid in "$relay_pid" "$sim_pid"; do
    if [[ -n "$pid" ]]; then kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true; fi
  done
}
trap 'code=$?; clean; if (( code != 0 )); then printf "Official parallel league failed during %s. No private data emitted.\n" "$phase" >&4; fi; rm -rf -- "$safe"' EXIT
started_ms="$(date +%s%3N)"
await_both() {
  local finished='' code=0 failed=unknown
  wait -n -p finished "$relay_pid" "$sim_pid" || code=$?
  if [[ "${finished:-}" == "$sim_pid" ]]; then failed=compute
  elif [[ "${finished:-}" == "$relay_pid" ]]; then failed=relay; fi
  if (( code == 0 )); then
    if [[ "$failed" == compute ]]; then
      wait "$relay_pid" || { code=$?; failed=relay; }
    else
      wait "$sim_pid" || { code=$?; failed=compute; }
    fi
  fi
  if (( code != 0 )); then
    printf 'Parallel process diagnostic: %s exit %d at G%d.\n' "$failed" "$code" "$g" >&4
    grep -E '^(Relay diagnostic: [A-Za-z]+ HTTP [0-9]+ line [0-9]+|Speed controller diagnostic: [A-Za-z]+( [a-zA-Z0-9_-]+\.py:[0-9]+){1,6}|Gradient worker diagnostic: [a-z-]+\.( [a-zA-Z0-9_-]+\.py:[0-9]+){0,5})$' "$safe/private.log" >&4 || true
    # Export only known labels and source frames. Keep raw worker output private.
    grep -E '^(Packet verifier diagnostic: (actor-probability-or-value|actor-index|actor-vector-shape|actor-policy-nonfinite|actor-policy-support|actor-policy-mass|actor-magnet-nonfinite|actor-magnet-support|actor-magnet-mass|actor-behavior-range|actor-behavior-mixture|actor-magnet-log|actor-value|battle-tensor|draft-tensor|selection-tensor|timeline|phase-coverage|seat-count|phase-or-seat|phase-input|payoff|terminal-payoff|match-metadata|audit-provenance|audit-coverage|audit-sequence|audit-actions|audit-rounds|audit-round-start|audit-round-end|audit-score|audit-action-policy|audit-draft-policy|unclassified-value)\.( (speed_profile_receive|shared_league_contract|pack_league_battle_audit)\.py:[1-9][0-9]*){0,5}|Gradient worker diagnostic: policy-boundary:(replay|receipt):(shape|index|behavior|policy-nonfinite|magnet-nonfinite|policy-support|magnet-support|policy-mass|magnet-mass)\.( (speed_warm_learner|shared_league_learner|two_player|integrated_policy_v1)\.py:[1-9][0-9]*){0,5})$' "$safe/private.log" >&4 || true
    return "$code"
  fi
  relay_pid=''; sim_pid=''
}
here="$PWD/ci"
cat > "$safe/askpass" <<'EOF'
#!/bin/sh
case "$1" in
  *Username*) echo x-access-token;;
  *Password*) printf '%s\n' "${HANDOFF_HTTP_TOKEN:?}";;
  *) exit 1;;
esac
EOF
chmod 700 "$safe/askpass"
remote=https://github.com/cueikusuta/p-rl1024-handoff-private.git
gs() {
  GIT_ASKPASS="$safe/askpass" GIT_TERMINAL_PROMPT=0 HANDOFF_HTTP_TOKEN="$token" \
   git -c credential.helper= -c http.followRedirects=false "$@"
}
phase=input
read -r session g pin source started deadline initial used rounds < <(python "$here/parallel-prod-config.py" "${1:?}")
export LEAGUE_PROD_ROUNDS="$rounds" LEAGUE_PROD_CPU=4
run_id="${GITHUB_RUN_ID:?}"
test "${GITHUB_RUN_ATTEMPT:?}" = 1
test "${LEAGUE_ACTOR_WIDTH:?}" = 18
cpu_count="$(nproc)"
test "$cpu_count" -ge 4
printf 'Runner CPU quota check: %s vCPUs visible; actor pool and learner target 4 workers.\n' "$cpu_count" >&3
mkdir -p "$safe/work"
git init -q "$safe/boot"
gs -C "$safe/boot" fetch -q --depth=1 "$remote" "refs/heads/$source"
test "$(git -C "$safe/boot" rev-parse FETCH_HEAD)" = "$pin"
git -C "$safe/boot" checkout -q --detach FETCH_HEAD
if test -e "$safe/boot/input/index.json" && python -c 'import json,sys; raise SystemExit(0 if "release_asset" in json.load(open(sys.argv[1])) else 1)' "$safe/boot/input/index.json"; then
  HANDOFF_HTTP_TOKEN="$token" python "$here/release_handoff.py" fetch "$safe/boot.tar.gz" "$safe/boot/input/index.json"
else
  cat "$safe"/boot/input/boot.part-* > "$safe/boot.tar.gz"
fi
python - "$safe" "$g" <<'PY'
import hashlib,json,sys
from pathlib import Path
d=Path(sys.argv[1]);i=json.loads((d/'boot/input/index.json').read_text())
g=int(sys.argv[2]);r=json.loads((d/'boot/return/done.json').read_text());k=json.loads((d/'boot/return/checkpoint-index.json').read_text())
assert i['generation']==r['generation']==k['generation']==g and i['parts']==len(list((d/'boot/input').glob('boot.part-*')))
assert r['matches']==r['audits']==1280 and r['updates']==40 and i['prior_checkpoint_sha256']==k['full_checkpoint_sha256']==r['checkpoint_sha256']
with (d/'boot.tar.gz').open('rb') as f: assert hashlib.file_digest(f,'sha256').hexdigest()==i['sha256']
PY
tar -xzf "$safe/boot.tar.gz" -C "$safe/work" --no-same-owner --no-same-permissions "bootstrap-g$g"
git init -q "$safe/actor"
gs -C "$safe/actor" fetch -q --depth=1 "$remote" refs/heads/bench20/1795784311/input
test "$(git -C "$safe/actor" rev-parse FETCH_HEAD)" = 8703a0fa1c07c941f6c49a2153dbe3d4a336f0dd
git -C "$safe/actor" checkout -q --detach FETCH_HEAD
cat "$safe"/actor/input/payload.part-* > "$safe/actor.tar.gz"
printf '%s  %s\n' d6734bbb5c5afbc6d65c22b67d9a24aca6c8d8553551ceb71b5766d8eab69835 "$safe/actor.tar.gz" | sha256sum --quiet -c -
tar -xzf "$safe/actor.tar.gz" -C "$safe/work" --no-same-owner --no-same-permissions engine plan.json priority light-source portable actor-native-overlay.patch
test "$(git -C "$safe/work/engine" rev-parse HEAD)" = 52db2cf0367579ee7f9b097a404649cdad47e903
git clone --quiet --no-local --depth=1 "file://$safe/work/engine" "$safe/work/vm-portable-engine"
git -C "$safe/work/vm-portable-engine" apply --check "$safe/work/actor-native-overlay.patch"
git -C "$safe/work/vm-portable-engine" apply "$safe/work/actor-native-overlay.patch"
export LEAGUE_RUNTIME="$safe/work" PYTHONPATH="$safe/work/engine:$here" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export RNAD_LEARNER_BACKEND=parallel RNAD_PARALLEL_VECTOR=0 RNAD_PREP_CODEC=orjson RNAD_PREP_FAST_JSON=1 RNAD_LEARNER_JSON_CODEC=orjson
cd "$safe/work/engine"

role="${LEAGUE_SPEED_ROLE:?}"
[[ "$role" == actor || "$role" == learner ]]
if [[ "$role" == actor ]]; then
  python "$here/install-league-actor-magnet.py" "$safe/work/vm-portable-engine"
fi
first_generation="$g"
boot="$safe/work/bootstrap-g$g"
ledger="$safe/ledger"
mkdir "$ledger"
for ((round=1; round<=rounds; round++)); do
  g=$((first_generation+round-1))
  export LEAGUE_WARM_ROUND="$round"
  phase=gate
  if (( round > 1 )); then
    export LEAGUE_WARM_ROUND="$round"
    env HANDOFF_TOKEN="$token" python -u "$here/parallel-prod-relay.py" gate 2>"$safe/gate-diagnostic" || {
      code=$?
      printf 'Parallel gate diagnostic: exit %d before G%d.\n' "$code" "$g" >&4
      grep -E '^Relay diagnostic: [A-Za-z]+ HTTP [0-9]+ line [0-9]+$' "$safe/gate-diagnostic" >&4 || true
      exit "$code"
    }
    if [[ "$role" == actor ]]; then
      phase=resume
      prev="$safe/resume-$((round-1))"
      git init -q "$prev"
      ref="refs/heads/ghprod-par/$run_id/verified-$((round-1))"
      gs -C "$prev" fetch -q --depth=1 "$remote" "$ref"
      git -C "$prev" checkout -q --detach FETCH_HEAD
      HANDOFF_HTTP_TOKEN="$token" python "$here/release_handoff.py" fetch "$prev/resume.tar.gz" "$prev/boot-release.json"
      tar -xzf "$prev/resume.tar.gz" -C "$prev" --no-same-owner --no-same-permissions "bootstrap-g$g"
      rm "$prev/resume.tar.gz"
      boot="$prev/bootstrap-g$g"
    fi
  fi
  work="$safe/training-g$g"
  mkdir -p "$work/cloud"
  phase=plan
  if [[ "$role" == actor ]] && ! python -c 'from scripts.rnad import shared_league_contract'; then
    python -m pip -q install --index-url https://download.pytorch.org/whl/cpu torch==2.5.1
    python -m pip -q install numpy==1.26.4 orjson==3.13.0 zstandard==0.25.0
  fi
  python "$here/long_state.py" plan "$boot" "$safe/work/plan.json" "$work/plan.json" "$g" "$session"
  python "$here/speed-priority.py" "$work/plan.json" "$safe/work/engine"
  if [[ "$role" == actor ]]; then
    phase=simulate-and-upload
    timeout --kill-after=4s 300s python -u "$here/parallel-prod-actor.py" "$work/plan.json" "$work/cloud" 0 &
    sim_pid=$!
    env HANDOFF_TOKEN="$token" python -u "$here/parallel-prod-relay.py" upload "$work/cloud" "$work/plan.json" "${LEAGUE_SPEED_SHARD:?}" &
    relay_pid=$!
    await_both
    python - "$work/cloud/work-result.json" "$g" >&3 <<'CPU'
import json,sys
v=json.load(open(sys.argv[1])); assert v['parallel_workers']==4 and v['available_vcpus']>=4
print(f"Actor G{int(sys.argv[2])}: 4 parallel workers, {v['available_vcpus']} vCPUs visible.")
CPU
    rm -rf -- "$work"
    if (( round > 1 )); then rm -rf -- "${boot%/*}"; fi
    continue
  fi
  phase=receive-and-learn
  printf 'Started official generation %s on 18 hosted actors.\n' "$g" >&3
  env HANDOFF_TOKEN="$token" python -u "$here/parallel-prod-relay.py" receive "$work/cloud" "$work/plan.json" &
  relay_pid=$!
  timeout --kill-after=4s 310s python -u "$here/speed-chain-generation.py" "$work" "$boot" &
  sim_pid=$!
  await_both
  precision_workers="$(grep -c '^Probability precision: widened positive support\.$' "$safe/private.log" || true)"
  printf 'G%s probability precision recovery: %s worker notices (run total).\n' "$g" "$precision_workers" >&3
  python - "$work/learner-cpu.json" "$g" >&3 <<'CPU'
import json,sys
v=json.load(open(sys.argv[1])); assert v['parallel_workers']==4 and v['available_vcpus']>=4
print(f"Learner G{int(sys.argv[2])}: 4 parallel workers, {v['available_vcpus']} vCPUs visible.")
CPU
  phase=verify-and-seal
  next="$safe/work/bootstrap-g$((g+1))"
  python "$here/long_state.py" next "$boot" "$work/output" "$next" "$started" "$deadline" "$run_id" "$initial"
  python "$here/compact-window.py" "$boot" "$work" "$next" "$ledger" "$run_id"
  rm -rf -- "$boot"
  boot="$next"
  if (( round < rounds )); then
    tmp="$safe/bridge-$round"
    mkdir "$tmp"
    archive="$safe/bridge-$round.tar.gz"
    tar -czf "$archive" -C "$safe/work" "bootstrap-g$((g+1))"
    if ! env HANDOFF_TOKEN="$token" python "$here/parallel-prod-relay.py" store-resume "$archive" "$tmp/boot-release.json" >"$safe/resume-diagnostic" 2>&1; then
      grep -E '^Relay diagnostic: [A-Za-z]+ HTTP [0-9]+ line [0-9]+$' "$safe/resume-diagnostic" >&4 || true
      printf 'Run-scoped resume checkpoint transfer failed at G%s.\n' "$((g+1))" >&4
      exit 1
    fi
    grep -Fx "Verified existing run-scoped resume asset after uncertain upload response." "$safe/resume-diagnostic" >&3 || true
    rm "$archive"
    git init -q "$tmp"
    git -C "$tmp" add -- boot-release.json
    git -C "$tmp" -c user.name=league-runner -c user.email=league-runner@users.noreply.github.com commit -qm 'Pin the verified run-scoped production transfer'
    ref="refs/heads/ghprod-par/$run_id/verified-$round"
    gs -C "$tmp" push -q "$remote" "HEAD:$ref"
    test "$(gs -C "$tmp" ls-remote --heads "$remote" "$ref" | cut -f1)" = "$(git -C "$tmp" rev-parse HEAD)"
    rm -rf "$work" "$tmp"
  fi
  printf 'Verified official generation %s: 1280 matches, 1280 audits, 40 ordered updates.\n' "$((g+1))" >&3
done
if [[ "$role" == actor ]]; then exit 0; fi
last_work="$work"
g=$((first_generation+rounds))
phase=save
target="$safe/save-g$g"
git init -q "$target"
mkdir "$target/input" "$target/return"
mv -- "$ledger" "$target/return/lineage"
tar -czf "$target/boot.tar.gz" -C "$safe/work" "bootstrap-g$g"
if ! HANDOFF_HTTP_TOKEN="$token" timeout -k 3s 80s python "$here/release_handoff.py" upload "$target/boot.tar.gz" "$session" "$g" "$target/input/release-transfer.json" "$run_id" 2>"$safe/release-diagnostic"; then
  grep -E '^Release diagnostic: (validation|repository|release-create|release-identity|asset-upload|asset-metadata|asset-readback|local-seal) (HTTP ([45][0-9][0-9]|0)|failed)$' "$safe/release-diagnostic" >&3 || printf 'Release diagnostic: no response within the save budget.\n' >&3
  exit 1
fi
cp "$last_work/strict.json" "$target/return/verification.json"
cp "$last_work/output/generation${g}-index.json" "$target/return/checkpoint-index.json"
cp "$last_work/output/generation${g}-report.json" "$target/return/report.json"
newused="$(python "$here/long-save-index.py" "$last_work" "$target" "$((g-1))" "$run_id" "$used")"
test "$newused" -le $((1900*1024*1024))
if ! test -e "$target/input/release-transfer.json"; then
  test "$((newused-used))" -le $((35*1024*1024))
fi
rm -f "$target/boot.tar.gz" "$target/input/release-transfer.json"
git -C "$target" add -- input return
git -C "$target" -c user.name=league-runner -c user.email=league-runner@users.noreply.github.com commit -qm 'Seal verified private league window and its generation lineage'
ref="refs/heads/ghlong/$session/g$g/input"
test "$(date +%s)" -lt "$deadline"
gs -C "$target" push -q "$remote" "HEAD:$ref"
test "$(gs -C "$target" ls-remote --heads "$remote" "$ref" | cut -f1)" = "$(git -C "$target" rev-parse HEAD)"
printf 'Saved generation %s privately with %s chained verified generations this window.\n' "$g" "$((g-first_generation))" >&3
