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
[[ "${GITHUB_RUN_ATTEMPT:?}" = 1 && "${GITHUB_RUN_ID:?}" =~ ^[0-9]+$ && "${1:?}" =~ ^(700|1000)$ && "${2:?}" =~ ^(aqbase001|coretrioaq001|base256|c005|early|late)$ ]]
test "$(nproc)" -ge 4
candidate="$1"
panel="$2"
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
read -r plan_ref plan_commit plan_digest <"$root/ci/g1000-training-panels-recovery-launch.txt"
[[ "$plan_ref" = eval/g1000/20261201-training-panels-plan && "$plan_commit" =~ ^[a-f0-9]{40}$ && "$plan_digest" =~ ^[a-f0-9]{64}$ ]]
pinned plan "$plan_ref" "$plan_commit"
printf '%s  %s\n' "$plan_digest" "$safe/plan/plan.json" | sha256sum --quiet -c -
python3 - "$safe/plan/plan.json" "$safe/pins.tsv" <<'PYPLAN'
import json,re,sys
p=json.load(open(sys.argv[1]))
assert p["schema"]=="g1000-frozen-training-panels-v1" and p["seed_start"]==915400001 and p["pairs"]==512
with open(sys.argv[2],"w") as out:
 for k in ("engine","700","1000"):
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
    member="bootstrap-g$kind"
  fi
  printf '%s  %s\n' "$archive" "$safe/$kind.tar.gz" | sha256sum --quiet -c -
  tar -xzf "$safe/$kind.tar.gz" -C "$safe/work" --no-same-owner --no-same-permissions "$member"
  rm -- "$safe/$kind.tar.gz"
done <"$safe/pins.tsv"
engine="$safe/work/engine"
test "$(git -C "$engine" rev-parse HEAD)" = 52db2cf0367579ee7f9b097a404649cdad47e903
test -z "$(git -C "$engine" status --porcelain --untracked-files=no)"
stage=verify-evaluator
evaluator="$root/ci/g1000-training-panels-eval.mjs"
python3 - "$safe/plan/plan.json" "$evaluator" <<'PYCODE'
import json,sys,hashlib
from pathlib import Path
p=json.load(open(sys.argv[1]))
assert hashlib.sha256(Path(sys.argv[2]).read_bytes()).hexdigest()==p["evaluator_sha256"]
PYCODE

stage=production-support
printf '%s  %s\n' a0a320b27d0fc093c84328559a0cc2865220595a7b645516fd4335874ced6285 "$root/ci/install-training-panels-support.py" cd1d813e1932be361f20b747a2d42ba7372dfdb82a57dd4a0398dafe9c408d97 "$root/ci/league-actor-magnet.mjs" | sha256sum --quiet -c -
python3 "$root/ci/install-training-panels-support.py" "$engine"
git -C "$engine" diff --check
test "$(git -C "$engine" diff --name-only)" = scripts/rnad/shared_league_actor.mjs
stage=compute
run_block() {
  local k="$1" first=$((915400001+128*$1))
  local diag="$safe/worker-$k.log"
  if ! node "$evaluator" "$engine" "$safe/work" "$candidate" "$panel" "$first" 128 "$safe/report/block-$k.json" >"$diag" 2>&1; then
    python3 - "$diag" >&4 <<'PYDIAG'
import re,sys
from pathlib import Path
s=Path(sys.argv[1]).read_text(errors="replace")
frames=list(dict.fromkeys(re.findall(r'([a-zA-Z0-9_-]+\.(?:js|mjs)):(\d+):\d+',s)))[:6]
tags=[v for v in ("AssertionError","TypeError","RangeError","redirectedPolicy","Incomplete","Unauthorized","Probability","Invalid RNAD") if v in s]
print("Frozen diagnostic classification:", ",".join(tags), ",".join("%s:%s"%x for x in frames))
PYDIAG
    return 1
  fi
}
pids=()
for k in 0 1 2 3; do (run_block "$k") & pids+=("$!"); done
ok=1
for pid in "${pids[@]}"; do wait "$pid" || ok=0; done
test "$ok" = 1
test "$(find "$safe/report" -maxdepth 1 -type f -name '*.json' | wc -l)" = 4
stage=private-save
printf '{"run":%s,"candidate":%s,"panel":"%s","plan":"%s","workflow":"%s","workers":4}\n' "$GITHUB_RUN_ID" "$candidate" "$panel" "$plan_digest" "${GITHUB_SHA:?}" >"$safe/report/seal.json"
git -C "$safe/report" init -q
git -C "$safe/report" add -- '*.json'
git -C "$safe/report" -c user.name=league-runner -c user.email=league-runner@users.noreply.github.com commit -qm 'Seal frozen paired evaluation shard'
ref="refs/heads/eval/g1000/training-panels-recovered-run-$GITHUB_RUN_ID/g$candidate-$panel"
test -z "$(gs -C "$safe/report" ls-remote --heads "$remote" "$ref")"
gs -C "$safe/report" push -q "$remote" "HEAD:$ref"
test "$(gs -C "$safe/report" ls-remote --heads "$remote" "$ref" | cut -f1)" = "$(git -C "$safe/report" rev-parse HEAD)"
printf 'Frozen evaluation panel sealed privately. Four workers, 3072 matches, no training.\n' >&3
