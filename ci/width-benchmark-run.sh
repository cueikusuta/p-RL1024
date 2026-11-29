#!/usr/bin/env bash
set -Eeuo pipefail
umask 077
safe="$(mktemp -d "${RUNNER_TEMP:?}/bench21.XXXXXXXX")"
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
trap 'code=$?; clean; if (( code != 0 )); then printf "Isolated league failed during %s. No private data emitted.\n" "$phase" >&4; fi; rm -rf -- "$safe"' EXIT
started_ms="$(date +%s%3N)"
await_both() {
  local finished code=0
  wait -n -p finished "$relay_pid" "$sim_pid" || code=$?
  if (( code == 0 )); then
    if [[ "$finished" == "$sim_pid" ]]; then wait "$relay_pid" || code=$?; else wait "$sim_pid" || code=$?; fi
  fi
  if (( code != 0 )); then grep -E '^Relay diagnostic: [A-Za-z]+ HTTP [0-9]+ line [0-9]+$' "$safe/private.log" >&4 || true; return "$code"; fi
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
session=1795815513
run_id="${GITHUB_RUN_ID:?}"
mkdir -p "$safe/work"
git init -q "$safe/boot"
# Start at the already verified historical G512 snapshot, rather than
# requiring one new host to produce byte-for-byte the old G512 learner result.
g=512
hydrate_benchmark_boot() {
  local root="$1" archive subdir
  subdir="$(mktemp -d "$safe/hydrate.XXXXXXXX")"
  archive="$subdir/input.tar.gz"
  HANDOFF_HTTP_TOKEN="$token" python "$here/width-benchmark-checkpoint.py" fetch "$archive" "$root/boot-release.json"
  tar -xzf "$archive" -C "$root" --no-same-owner --no-same-permissions boot
  rm -- "$archive"
}
source=ghlong/1795815513/g512/input
pin="$(gs -C "$safe/boot" ls-remote --heads "$remote" "refs/heads/$source" | cut -f1)"
[[ "$pin" == "a22a7119c61516f43e410eed909538f8e2bc3eb0" ]]
gs -C "$safe/boot" fetch -q --depth=1 "$remote" "refs/heads/$source"
test "$(git -C "$safe/boot" rev-parse FETCH_HEAD)" = "$pin"
git -C "$safe/boot" checkout -q --detach FETCH_HEAD
cat "$safe"/boot/input/boot.part-* > "$safe/boot.tar.gz"
python - "$safe" "$g" <<'PY'
import hashlib,json,sys
from pathlib import Path
d=Path(sys.argv[1]);i=json.loads((d/'boot/input/index.json').read_text())
assert i['generation']==int(sys.argv[2])==512 and i['parts']==len(list((d/'boot/input').glob('boot.part-*')))
r=json.loads((d/'boot/return/done.json').read_text())
k=json.loads((d/'boot/return/checkpoint-index.json').read_text())
assert r['generation']==k['generation']==512 and r['workflow_run']==46117675902
assert r['matches']==r['audits']==1280 and r['updates']==40 and r['checkpoint_sha256']==i['prior_checkpoint_sha256']==k['full_checkpoint_sha256']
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
printf 'Pinned speed test input checked; no production update.\n' >&3


role="${LEAGUE_SPEED_ROLE:?}"
[[ "$role" == actor || "$role" == learner ]]
initial_g="$g"
initial_boot="$safe/work/bootstrap-g$initial_g"
for round in 1 2 3; do
g=$((initial_g+round-1))
boot="$initial_boot"
export LEAGUE_WARM_ROUND="$round"
phase=gate
gate_started_ms="$(date +%s%3N)"
if (( round > 1 )); then
  env HANDOFF_TOKEN="$token" python -u "$here/width-benchmark-relay.py" gate
  gate_ready_ms="$(date +%s%3N)"
  phase=resume
  prior="$safe/resume-$round"
  git init -q "$prior"
  source_ref="refs/heads/ghspeed-width/$run_id/verified-$((round-1))"
  pin="$(gs -C "$prior" ls-remote --heads "$remote" "$source_ref" | cut -f1)"
  [[ "$pin" =~ ^[0-9a-f]{40}$ ]]
  gs -C "$prior" fetch -q --depth=1 "$remote" "$source_ref"
  test "$(git -C "$prior" rev-parse FETCH_HEAD)" = "$pin"
  git -C "$prior" checkout -q --detach FETCH_HEAD
  hydrate_benchmark_boot "$prior"
  boot="$prior/boot"
  python "$here/speed-chain-state.py" verify "$prior" "$g" "$run_id"
  printf 'Chain round %s: gate wait %sms, resume hydration %sms.\n' "$round" "$((gate_ready_ms-gate_started_ms))" "$(( $(date +%s%3N)-gate_ready_ms ))" >&3
fi
work="$safe/speed-$round"
output="$safe/result-$round"
mkdir -p "$work/cloud"
round_started_ms="$(date +%s%3N)"
phase=plan
if [[ "$role" == actor ]] && ! python -c 'from scripts.rnad import shared_league_contract'; then
  python -m pip -q install --index-url https://download.pytorch.org/whl/cpu torch==2.5.1
  python -m pip -q install numpy==1.26.4 orjson==3.13.0 zstandard==0.25.0
fi
python "$here/long_state.py" plan "$boot" "$safe/work/plan.json" "$work/plan.json" "$g" "$session"
python "$here/speed-priority.py" "$work/plan.json" "$safe/work/engine"
if [[ "$role" == actor ]]; then
  phase=simulate-and-upload
  timeout --kill-after=4s 240s python -u "$here/width-benchmark-actor.py" "$work/plan.json" "$work/cloud" 0 &
  sim_pid=$!
  env HANDOFF_TOKEN="$token" python -u "$here/width-benchmark-relay.py" upload "$work/cloud" "$work/plan.json" "${LEAGUE_SPEED_SHARD:?}" &
  relay_pid=$!
  await_both
  printf 'Actor verified replay round %s.\n' "$round" >&3
  rm -rf -- "$work"
  continue
fi
phase=receive-and-learn
env HANDOFF_TOKEN="$token" python -u "$here/width-benchmark-relay.py" receive "$work/cloud" "$work/plan.json" &
relay_pid=$!
timeout --kill-after=4s 260s python -u "$here/speed-chain-generation.py" "$work" "$boot" &
sim_pid=$!
await_both
phase=checkpoint
mkdir -p "$output"
python "$here/speed-chain-state.py" next "$boot" "$work/output" "$output/boot" "$g" "$run_id" "$safe"
if ! python - "$work" "$output" "$run_id" "$round_started_ms" "$round" "$g" <<'PY'
import hashlib,json,os,shutil,sys,time,traceback
try:
    from pathlib import Path
    work,out=map(Path,sys.argv[1:3])
    r=json.loads((work/'result.json').read_text()); v=json.loads((work/'strict.json').read_text())
    g=int(sys.argv[6]);round=int(sys.argv[5]);assert g==511+round
    assert r['generation']==g and r['accepted']==v['accepted']==r['audits']==v['audits']==1280
    assert r['actual_ordered_updates']==40 and all('updated_ms' in x for x in r['optimizer_events'])
    width=int(os.environ['LEAGUE_ACTOR_WIDTH'])
    assert width in (8,12,16,17,18)
    assert len(v['pairs'])==1280 and len(v['all_packet_times_ms'])==160 and r['cloud']['waves']==3*width
    digests={k:hashlib.sha256(json.dumps({n:p[i] for n,p in v['pairs'].items()},sort_keys=True).encode()).hexdigest()
             for i,k in enumerate(('matches_sha256','audits_sha256'))}
    cp=work/'output'/f'checkpoint-g{g+1}.pt'
    assert 0<cp.stat().st_size<=32*1024**2 and hashlib.sha256(cp.read_bytes()).hexdigest()==r['checkpoint_sha256']
    boot=out/'boot'
    index=json.loads((boot/'checkpoint-index.json').read_text())
    assert index['prior_generation_checkpoint_sha256']==r['checkpoint_sha256'] and index['generation']==g+1
    mbytes=sum(z.stat().st_size for z in boot.rglob('*') if z.is_file())
    assert 0<mbytes<=90*1024**2
    (out/'checkpoint-index.json').write_bytes((work/'output'/f'generation{g+1}-index.json').read_bytes())
    t=r['dispatch_ms']; ev=r['optimizer_events']
    m=dict(workflow_run=int(sys.argv[3]),generation_in=g,generation_out=g+1,resume_bytes=mbytes,bootstrap_checkpoint_sha256=index['sha256'],accepted=1280,audits=1280,updates=40,
      acquisition_s=(max(v['all_packet_times_ms'].values())-t)/1000, first_accepted_s=(min(v['all_packet_times_ms'].values())-t)/1000,
      receipt_s=(r['cloud']['end']-t)/1000, release_40_s=(ev[-1]['released_ms']-t)/1000,
      update_40_s=(ev[-1]['updated_ms']-t)/1000, verified_checkpoint_s=r['active_elapsed_s'],
      started_ms=int(sys.argv[4]), before_push_ms=int(time.time()*1000), checkpoint_sha256=r['checkpoint_sha256'],**digests)
    p=json.loads((work/'learner-profile.json').read_text())
    assert len(p)==40
    m['profile_wall_s']=dict(zip(('wait_for_batch','parallel_compute','combine'),(sum(t[0][i] for t in p)/1e9 for i in range(3)),strict=True))
    m['profile_worker_s']=dict(zip(('read_and_parse','forward','backward','copy_gradient'),(sum(t[1][i] for t in p)/1e9 for i in range(4)),strict=True))
    m['round']=round
    m['actors']=width
    m['ready50_s']=(sorted(v['all_packet_times_ms'].values())[79]-t)/1000
    (out/'metrics.json').write_text(json.dumps(m,sort_keys=True)+'\n')
except Exception as e:
    loc=traceback.extract_tb(e.__traceback__)[-1].lineno
    label=str(e) if str(e) in ('match-or-audit-parity','reference-checkpoint-parity') else 'private'
    print(f'Chain checkpoint diagnostic: {type(e).__name__} line {loc} {label}',file=sys.stderr,flush=True)
    raise
PY
then
  grep -m 2 -E '^Chain checkpoint diagnostic: [A-Za-z]+ line [0-9]+ (private|match-or-audit-parity|reference-checkpoint-parity)$' "$safe/private.log" >&4 || true
  exit 1
fi
archive="$safe/boot-sealed-$round.tar.gz"
tar -czf "$archive" -C "$output" boot
HANDOFF_HTTP_TOKEN="$token" python "$here/width-benchmark-checkpoint.py" upload "$archive" "$session" "$((g+1))" "$safe/asset-$round.json" "$run_id"
python - "$safe/asset-$round.json" "$output/boot-release.json" <<'PIN'
import json,sys
from pathlib import Path
a=json.loads(Path(sys.argv[1]).read_text())
Path(sys.argv[2]).write_text(json.dumps({"release_asset":a}))
PIN
git init -q "$output"
git -C "$output" add -- metrics.json checkpoint-index.json boot-release.json
git -C "$output" -c user.name=league-runner -c user.email=league-runner@users.noreply.github.com commit -qm 'Seal checked experimental next generation'
ref="refs/heads/ghspeed-width/$run_id/$round"
gs -C "$output" push -q "$remote" "HEAD:$ref"
test "$(gs -C "$output" ls-remote --heads "$remote" "$ref" | cut -f1)" = "$(git -C "$output" rev-parse HEAD)"
verify="$safe/readback-$round"
git init -q "$verify"
gs -C "$verify" fetch -q --depth=1 "$remote" "$ref"
test "$(git -C "$verify" rev-parse FETCH_HEAD)" = "$(git -C "$output" rev-parse HEAD)"
git -C "$verify" checkout -q --detach FETCH_HEAD
hydrate_benchmark_boot "$verify"
python "$here/speed-chain-state.py" verify "$verify" "$((g+1))" "$run_id"
verified_ref="refs/heads/ghspeed-width/$run_id/verified-$round"
gs -C "$output" push -q "$remote" "HEAD:$verified_ref"
test "$(gs -C "$output" ls-remote --heads "$remote" "$verified_ref" | cut -f1)" = "$(git -C "$output" rev-parse HEAD)"
printf 'Chain round %s advanced G%s: private durable resume verified at epoch-ms %s.\n' "$round" "$((g+1))" "$(date +%s%3N)" >&3
rm -rf -- "$work" "$verify"
done

# Wait for verified Git references without polling the REST release list.
