#!/usr/bin/env bash
set -Eeuo pipefail
umask 077
stage=setup
root="$PWD"
safe="$(mktemp -d "${RUNNER_TEMP:?}/league-frozen.XXXXXXXX")"
exec 3>&1 4>&2
trap 'code=$?; if ((code)); then printf "Frozen evaluation failed in %s (exit %d). No private data emitted.\n" "$stage" "$code" >&4; fi; rm -rf -- "$safe"' EXIT
exec >"$safe/private.log" 2>&1
token="${HANDOFF_TOKEN:?}"; unset HANDOFF_TOKEN
[[ "${GITHUB_RUN_ATTEMPT:?}" = 1 && "${GITHUB_RUN_ID:?}" =~ ^[0-9]+$ && "${1:?}" =~ ^[0-3]$ && "${2:?}" =~ ^m(800900|900800)$ ]]
test "$(nproc)" -ge 4
shard="$1"
mask="${2#m}"
cat > "$safe/askpass" <<'ASK'
#!/bin/sh
case "$1" in
  *Username*) echo x-access-token;;
  *Password*) printf '%s\n' "${HANDOFF_HTTP_TOKEN:?}";;
  *) exit 1;;
esac
ASK
chmod 700 "$safe/askpass"
remote=https://github.com/cueikusuta/p-rl1024-handoff-private.git
gs() {
  GIT_ASKPASS="$safe/askpass" GIT_TERMINAL_PROMPT=0 HANDOFF_HTTP_TOKEN="$token" \
    git -c credential.helper= -c http.followRedirects=false "$@"
}
pinned() {
  mkdir "$safe/$1"
  git -C "$safe/$1" init -q
  gs -C "$safe/$1" fetch -q --depth=1 "$remote" "refs/heads/$2"
  test "$(git -C "$safe/$1" rev-parse FETCH_HEAD)" = "$3"
  git -C "$safe/$1" checkout -q --detach FETCH_HEAD
}
stage=plan
# Plan reference pin and file digest are set by the finalized launch commit.
read -r plan_ref plan_commit plan_digest <"$root/ci/g900-reciprocal-draft-launch.txt"
[[ "$plan_ref" = eval/g900/20261201-reciprocal-draft-plan && "$plan_commit" =~ ^[a-f0-9]{40}$ && "$plan_digest" =~ ^[a-f0-9]{64}$ ]]
pinned plan "$plan_ref" "$plan_commit"
printf '%s  %s\n' "$plan_digest" "$safe/plan/plan.json" | sha256sum --quiet -c -
python3 - "$safe/plan/plan.json" "$safe/pins.tsv" <<'PYPLAN'
import json,re,sys
p=json.load(open(sys.argv[1]))
assert p["schema"]=="g900-reciprocal-draft-v1" and p["seed_firsts"]==[913110001,913120001,913120513,913121025] and p["pairs_per_shard"]==512
with open(sys.argv[2],"w") as out:
 for k in ("engine","800","900"):
  s=p["inputs"][k]
  assert re.fullmatch(r"[a-z0-9/-]+",s["ref"]) and re.fullmatch(r"[a-f0-9]{40}",s["commit"]) and re.fullmatch(r"[a-f0-9]{64}",s["archive_sha256"])
  print(k,s["ref"],s["commit"],s["archive_sha256"],file=out)
PYPLAN
mkdir "$safe/work" "$safe/report"
while read -r kind ref sha archive; do
  stage="verified-input-$kind"
  pinned "$kind" "$ref" "$sha"
  if [[ "$kind" = engine ]]; then
    cat "$safe/$kind"/input/payload.part-* > "$safe/$kind.tar.gz"
    member=engine
  else
    HANDOFF_HTTP_TOKEN="$token" python3 "$root/ci/release_handoff.py" fetch "$safe/$kind.tar.gz" "$safe/$kind/input/index.json"
    member="bootstrap-g$kind/actor"
  fi
  printf '%s  %s\n' "$archive" "$safe/$kind.tar.gz" | sha256sum --quiet -c -
  tar -xzf "$safe/$kind.tar.gz" -C "$safe/work" --no-same-owner --no-same-permissions "$member"
  rm -- "$safe/$kind.tar.gz"
done <"$safe/pins.tsv"
engine="$safe/work/engine"
test "$(git -C "$engine" rev-parse HEAD)" = 52db2cf0367579ee7f9b097a404649cdad47e903
test -z "$(git -C "$engine" status --porcelain --untracked-files=no)"
stage=pin-executables
evaluator="$root/ci/g900-reciprocal-draft-eval.mjs"
composer="$root/ci/g900-reciprocal-draft-compose.py"
control="$root/ci/g900-reciprocal-draft-control.py"
python3 - "$safe/plan/plan.json" "$evaluator" "$composer" "$control" <<'PYCODE'
import json,sys,hashlib
from pathlib import Path
p=json.load(open(sys.argv[1]))
for name,path in zip(("evaluator","compose","control"),sys.argv[2:]):
 assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==p[name+"_sha256"]
PYCODE
stage=exact-controls
for gen in 800 900; do
  python3 "$composer" "$safe/work" "$gen$gen" "$safe/plan/plan.json" "$safe/work/control-$gen"
  for first in 913110001 913120001; do
    node "$evaluator" "$engine" "$first" 2 "$safe/control-$gen-$first.json" "$gen" AQ "$safe/work/control-$gen"
    python3 "$control" "$safe/plan/plan.json" "$gen" "$first" "$safe/control-$gen-$first.json"
  done
done
stage=compose
python3 "$composer" "$safe/work" "$mask" "$safe/plan/plan.json" "$safe/work/hybrid"
stage=compute
starts=(913110001 913120001 913120513 913121025)
run_block() {
  local k="$1" first=$((starts[shard]+128*$1))
  node "$evaluator" "$engine" "$first" 128 "$safe/report/block-$k.json" "${mask:3}" AQ "$safe/work/hybrid"
}
pids=()
for k in 0 1 2 3; do (run_block "$k") & pids+=("$!"); done
ok=1
for pid in "${pids[@]}"; do wait "$pid" || ok=0; done
test "$ok" = 1
test "$(find "$safe/report" -maxdepth 1 -type f -name '*.json' | wc -l)" = 4
stage=private-save
printf '{"run":%s,"shard":%s,"mask":"%s","plan":"%s","workflow":"%s","workers":4,"control_matches_exact":16}\n' "$GITHUB_RUN_ID" "$shard" "$mask" "$plan_digest" "${GITHUB_SHA:?}" >"$safe/report/seal.json"
git -C "$safe/report" init -q
git -C "$safe/report" add -- '*.json'
git -C "$safe/report" -c user.name=league-runner -c user.email=league-runner@users.noreply.github.com commit -qm 'Seal frozen paired evaluation shard'
ref="refs/heads/eval/g900/reciprocal-draft-run-$GITHUB_RUN_ID/m$mask-shard-$shard"
test -z "$(gs -C "$safe/report" ls-remote --heads "$remote" "$ref")"
gs -C "$safe/report" push -q "$remote" "HEAD:$ref"
test "$(gs -C "$safe/report" ls-remote --heads "$remote" "$ref" | cut -f1)" = "$(git -C "$safe/report" rev-parse HEAD)"
printf 'Frozen evaluation shard %d sealed privately. Four workers, 1024 hybrid matches, exact controls, compact PP default, no training.\n' "$shard" >&3
