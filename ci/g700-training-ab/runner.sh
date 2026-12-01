#!/usr/bin/env bash
set -Eeuo pipefail
umask 077
root="$PWD"
lab="$root/ci/g700-training-ab"
safe="$(mktemp -d "${RUNNER_TEMP:?}/g700-training-ab.XXXXXXXX")"
phase=setup
exec 3>&1 4>&2
trap 'code=$?; if ((code)); then printf "G700 isolated training failed in %s (exit %s); no private data emitted.\n" "$phase" "$code" >&4; fi; rm -rf -- "$safe"' EXIT
exec >"$safe/private.log" 2>&1
[[ "${GITHUB_RUN_ATTEMPT:?}" = 1 && "${GITHUB_RUN_ID:?}" =~ ^[0-9]+$ && "${GITHUB_SHA:?}" =~ ^[a-f0-9]{40}$ ]]
[[ "${1:?}" =~ ^(control|draft-1x|history-wide|priority-off)$ && "${2:?}" =~ ^[01]$ ]]
[[ "${3:-1}" =~ ^([1-9]|1[0-9]|20)$ ]]
arm="$1"; rep="$2"; n="${3:-1}"
token="${HANDOFF_TOKEN:?}"; unset HANDOFF_TOKEN
test "$(nproc)" -ge 4
cat >"$safe/askpass" <<'EOF'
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
pinned() {
  mkdir "$1"
  git -C "$1" init -q
  gs -C "$1" fetch -q --depth=1 "$remote" "refs/heads/$2"
  test "$(git -C "$1" rev-parse FETCH_HEAD)" = "$3"
  git -C "$1" checkout -q --detach FETCH_HEAD
}
phase=plan
read -r plan_ref plan_commit launch_digest <"$root/ci/g700-training-ab-launch.txt"
[[ "$plan_ref" = lab/g700-training-ab/plan-20261201-pilot && "$plan_commit" =~ ^[a-f0-9]{40}$ && "$launch_digest" =~ ^[a-f0-9]{64}$ ]]
pinned "$safe/plan-repo" "$plan_ref" "$plan_commit"
plan="$safe/plan-repo/plan.json"
printf '%s  %s\n' "$launch_digest" "$plan" | sha256sum --quiet -c -
python - "$plan" "$safe/pins.tsv" "$arm" "$rep" "$n" <<'PY'
import json,re,sys
p=json.load(open(sys.argv[1]))
assert p['schema']=='g700-training-ablation-v1' and sys.argv[3] in p['arms']
assert sys.argv[4] in p['replicate_seed_offsets'] and 1<=int(sys.argv[5])<=p['protocol']['max_horizon']
sources=['engine','700']
if sys.argv[3]=='history-wide':sources+=['693','699']
if sys.argv[3]=='control' and sys.argv[4]=='0':sources+=['706']
with open(sys.argv[2],'w') as f:
 for k in sources:
  v=p['inputs'][k]
  assert re.fullmatch(r'[a-z0-9/-]+',v['ref']) and re.fullmatch(r'[a-f0-9]{40}',v['commit']) and re.fullmatch(r'[a-f0-9]{64}',v['archive_sha256'])
  print(k,v['ref'],v['commit'],v['archive_sha256'],file=f)
PY
mkdir -p "$safe/work" "$safe/report" "$safe/refs"
while read -r kind ref pin sha; do
 phase="input-$kind"
 if [[ "$kind" == "700" ]]; then
   store="$safe/refs/g700"
 else
   store="$safe/refs/$kind"
 fi
 pinned "$store" "$ref" "$pin"
 case "$kind" in
 engine)
   cat "$store"/input/payload.part-* >"$safe/input.tar.gz"
   members=(engine plan.json priority light-source portable actor-native-overlay.patch);;
 706)
   test -f "$store/return/lineage/g701.json"
   continue;;
 *)
   HANDOFF_HTTP_TOKEN="$token" python "$root/ci/release_handoff.py" fetch "$safe/input.tar.gz" "$store/input/index.json"
   members=("bootstrap-g$kind");;
 esac
 printf '%s  %s\n' "$sha" "$safe/input.tar.gz" | sha256sum --quiet -c -
 if [[ "$kind" == 700 ]]; then
   mkdir "$safe/original"
   dest="$safe/original"
 else dest="$safe/work"; fi
 tar -xzf "$safe/input.tar.gz" -C "$dest" --no-same-owner --no-same-permissions "${members[@]}"
 rm -- "$safe/input.tar.gz"
done <"$safe/pins.tsv"
phase=drivers
engine="$safe/work/engine"
portable="$safe/work/vm-portable-engine"
test "$(git -C "$engine" rev-parse HEAD)" = 52db2cf0367579ee7f9b097a404649cdad47e903
test -z "$(git -C "$engine" status --porcelain --untracked-files=no)"
git clone --quiet --no-local --depth=1 "file://$engine" "$portable"
git -C "$portable" apply --check "$safe/work/actor-native-overlay.patch"
git -C "$portable" apply "$safe/work/actor-native-overlay.patch"
# Exact original G700-era fork. No credentials sent to this public Git fetch.
git init --quiet "$safe/public"
git -C "$safe/public" -c credential.helper= -c http.followRedirects=false fetch --quiet --depth=1 https://github.com/cueikusuta/p-RL1024.git 3287f8b8ae6e75f4b54e989fe376bdb50351af38
test "$(git -C "$safe/public" rev-parse FETCH_HEAD)" = 3287f8b8ae6e75f4b54e989fe376bdb50351af38
mkdir "$safe/reference"
python - "$safe/public" "$safe/reference" "$plan" <<'PY'
from pathlib import Path
import json,re,subprocess,sys
for name in json.loads(Path(sys.argv[3]).read_bytes())['drivers_sha256']:
 assert re.fullmatch(r'[a-zA-Z0-9_.-]+\.py',name)
 source=subprocess.check_output(['git','-C',sys.argv[1],'show','FETCH_HEAD:ci/'+name])
 (Path(sys.argv[2])/name).write_bytes(source.rstrip()+b'\n')
PY
drivers="$safe/drivers"
python "$lab/patch.py" "$engine" "$portable" "$drivers" "$safe/reference" "$arm" "$plan"
export LEAGUE_RUNTIME="$safe/work" PYTHONPATH="$engine:$drivers:$lab" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 LEAGUE_PROD_CPU=4 LEAGUE_SPEED_SHARD=0 LEAGUE_ACTOR_WIDTH=1
export RNAD_LEARNER_BACKEND=parallel RNAD_PARALLEL_VECTOR=0 RNAD_PREP_CODEC=orjson RNAD_PREP_FAST_JSON=1 RNAD_LEARNER_JSON_CODEC=orjson
cd "$engine"
phase=checkpoint-prep
extra=()
if [[ "$arm" = history-wide ]]; then extra=(--g693 "$safe/work/bootstrap-g693" --g699 "$safe/work/bootstrap-g699"); fi
python "$lab/prepare.py" initial "$safe/original/bootstrap-g700" "$safe/work/bootstrap-g700" "$plan" "$arm" "$rep" "${extra[@]}"
mkdir "$safe/generations"
for ((g=700;g<700+n;g++)); do
 phase="train-$g"
 input="$safe/work/bootstrap-g$g"
 work="$safe/work/training-g$g"
 next="$safe/work/bootstrap-g$((g+1))"
 mkdir "$work"
 python "$drivers/long_state.py" plan "$input" "$safe/work/plan.json" "$work/plan.json" "$g" "$GITHUB_RUN_ID"
 python "$drivers/speed-priority.py" "$work/plan.json" "$engine"
 timeout --kill-after=8s 46m python -u "$drivers/speed-chain-generation.py" "$work" "$input"
 phase="verify-$g"
 python "$lab/prepare.py" next "$input" "$work/output" "$next" "$arm"
 python "$lab/verify_generation.py" "$input" "$work" "$next" "$safe/refs/706/return/lineage/g$((g+1)).json" "$safe/generations/g$((g+1)).json"
 rm -rf -- "$work"
 if ((g>700)); then rm -rf -- "$input"; fi
 printf 'Verified isolated G%s, 1280 matches and 40 ordered updates. No promotion.\n' "$((g+1))" >&3
done
phase=seal
end=$((700+n))
python - "$safe/generations" "$safe/rows.json" <<'PY'
from pathlib import Path
import sys,json
base=Path(sys.argv[1]); p=Path(sys.argv[2])
p.write_text(json.dumps({'generations':[json.loads(f.read_bytes()) for f in sorted(base.glob('g*.json'))]}))
PY
python "$lab/report.py" "$plan" "$safe/work" "$safe/rows.json" "$safe/report/report.json" "$arm" "$rep" "$GITHUB_RUN_ID" "$GITHUB_SHA"
tar -czf "$safe/final.tar.gz" -C "$safe/work" "bootstrap-g$end"
# Reserve caps are inherited from the existing transport. Private release only.
case "$arm" in control) a=0;; draft-1x) a=1;; history-wide) a=2;; priority-off) a=3;; esac
session="$((9877000000+rep*10+a))"
HANDOFF_HTTP_TOKEN="$token" python "$root/ci/release_handoff.py" upload "$safe/final.tar.gz" "$session" "$end" "$safe/asset.json" "$GITHUB_RUN_ID"
python - "$safe/asset.json" "$safe/report/index.json" "$end" <<'PY'
from pathlib import Path
import json,sys
asset=json.loads(Path(sys.argv[1]).read_bytes())
Path(sys.argv[2]).write_text(json.dumps({'generation':int(sys.argv[3]),'release_asset':asset})+'\n')
PY
git -C "$safe/report" init -q
git -C "$safe/report" add -- report.json index.json
git -C "$safe/report" -c user.name=league-runner -c user.email=league-runner@users.noreply.github.com commit -qm 'Seal private experiment checkpoint and training report'
ref="refs/heads/lab/g700-training-ab/run-$GITHUB_RUN_ID/$arm-r$rep"
test -z "$(gs -C "$safe/report" ls-remote --heads "$remote" "$ref")"
gs -C "$safe/report" push -q "$remote" "HEAD:$ref"
test "$(gs -C "$safe/report" ls-remote --heads "$remote" "$ref" | cut -f1)" = "$(git -C "$safe/report" rev-parse HEAD)"
printf 'Sealed isolated experiment result, no production changes.\n' >&3
