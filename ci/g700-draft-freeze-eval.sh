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
[[ "${GITHUB_RUN_ATTEMPT:?}" = 1 && "${GITHUB_RUN_ID:?}" =~ ^[0-9]+$ && "${1:?}" =~ ^[a-z0-9-]+$ ]]
test "$(nproc)" -ge 4
cell="$1"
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
read -r plan_ref plan_commit plan_digest <"$root/ci/g700-draft-freeze-eval-launch.txt"
[[ "$plan_ref" = eval/g700/draft-freeze-plan-* && "$plan_commit" =~ ^[a-f0-9]{40}$ && "$plan_digest" =~ ^[a-f0-9]{64}$ ]]
pinned plan "$plan_ref" "$plan_commit"
printf '%s  %s\n' "$plan_digest" "$safe/plan/plan.json" | sha256sum --quiet -c -
python3 - "$safe/plan/plan.json" "$cell" "$safe/pins.tsv" <<'PYPLAN'
import json,re,sys
from pathlib import Path
p=json.loads(Path(sys.argv[1]).read_bytes())
assert p['schema']=='g754-draft-freeze-eval-v1'
first,n=p['cohort']['first'],p['cohort']['pairs']
assert (first,n)==(918520000,1024)
c=[x for x in p['cells'] if x['id']==sys.argv[2]]
assert len(c)==1
c=c[0]; arm,rep,g,o=(c[k] for k in ('arm','replica','generation','opponent'))
assert arm in ('control','draft-frozen') and rep in (2,3,4,5) and g==760 and o in ('AQ','Basic')
assert c['id']==f'{arm}-r{rep}-{o.lower()}'
def spec(s,pattern):
 assert re.fullmatch(pattern,s['ref']) and re.fullmatch(r'[a-f0-9]{40}',s['commit'])
 assert re.fullmatch(r'[a-f0-9]{64}',s['archive_sha256'])
 return (s['ref'],s['commit'],s['archive_sha256'])
root=r'lab/g754-draft-freeze/run-' if arm=='draft-frozen' else r'lab/g700-training-ab/near-run-'
with open(sys.argv[3],"w") as f:
 print(arm,rep,g,o,first,n,file=f)
 print(*spec(p['engine'],r'bench20/[0-9]+/input'),file=f)
 print(*spec(c['input'],root+fr'[0-9]+/{arm}-r{rep}/g760'),file=f)
 print(c['input']['actor_sha256'],file=f)
PYPLAN
{
 read -r arm replica generation opp first pairs
 read -r e_ref e_head e_archive
 read -r a_ref a_head a_archive
 read -r donor_pin
} < "$safe/pins.tsv"
mkdir "$safe/work" "$safe/report"
stage=verified-engine
pinned engine "$e_ref" "$e_head"
cat "$safe"/engine/input/payload.part-* >"$safe/engine.tar.gz"
printf '%s  %s\n' "$e_archive" "$safe/engine.tar.gz" | sha256sum --quiet -c -
tar -xzf "$safe/engine.tar.gz" -C "$safe/work" --no-same-owner --no-same-permissions engine
engine="$safe/work/engine"
test "$(git -C "$engine" rev-parse HEAD)" = 52db2cf0367579ee7f9b097a404649cdad47e903
test -z "$(git -C "$engine" status --porcelain --untracked-files=no)"
stage=verified-donor
pinned donor "$a_ref" "$a_head"
index="$safe/donor/index.json"
HANDOFF_HTTP_TOKEN="$token" python3 "$root/ci/release_handoff.py" fetch "$safe/donor.tar.gz" "$index"
printf '%s  %s\n' "$a_archive" "$safe/donor.tar.gz" | sha256sum --quiet -c -
tar -xzf "$safe/donor.tar.gz" -C "$safe/work" --no-same-owner --no-same-permissions "bootstrap-g$generation/actor"
donor="$safe/work/bootstrap-g$generation/actor"
actual="$(sha256sum "$donor/manifest.json" | cut -d' ' -f1)"
if [[ "$donor_pin" != - ]]; then test "$actual" = "$donor_pin"; fi
stage=verified-evaluator
python3 - "$safe/plan/plan.json" "$root/ci/g700-multipolicy-eval.mjs" <<'PYVERIFY'
import hashlib,json,sys
from pathlib import Path
assert json.loads(Path(sys.argv[1]).read_bytes())['evaluator_sha256']==hashlib.sha256(Path(sys.argv[2]).read_bytes()).hexdigest()
PYVERIFY
printf '{"evaluator_manifest":"%s","donor":"%s","arm":"%s","opponent":"%s","generation":%s,"replica":%s}\n' "$actual" "$actual" "$arm" "$opp" "$generation" "$replica" >"$safe/report/ablation-provenance.json"
stage=compute
run_block() {
  local k="$1" n=$((pairs/4))
  local diag="$safe/worker-$k.log"
  if ! node "$root/ci/g700-multipolicy-eval.mjs" "$engine" "$((first+n*k))" "$n" "$safe/report/block-$k.json" "$generation" "$opp" "$donor" >"$diag" 2>&1; then
    python3 - "$diag" >&4 <<'PYDIAG'
import re,sys
from pathlib import Path
s=Path(sys.argv[1]).read_text(errors="replace")
frames=list(dict.fromkeys(re.findall(r'([A-Za-z0-9_-]+\.(?:js|mjs)):(\d+):\d+',s)))[:7]
tags=[v for v in ("AssertionError","TypeError","RangeError","Expected a resolved non-draw battle","Match stalled","Decision cap exceeded","nominal pool","Invalid RNAD","Unaccepted","Missing round context") if v in s]
print("Frozen evaluator diagnostic:", ",".join(tags), ",".join("%s:%s"%x for x in frames))
PYDIAG
    return 1
  fi
}
pids=()
for k in 0 1 2 3; do (run_block "$k") & pids+=("$!"); done
ok=1
for pid in "${pids[@]}"; do wait "$pid" || ok=0; done
test "$ok" = 1
test "$(find "$safe/report" -maxdepth 1 -type f -name '*.json' | wc -l)" = 5
stage=private-save
printf '{"run":%s,"cell":"%s","plan":"%s","workflow":"%s","workers":4}\n' "$GITHUB_RUN_ID" "$cell" "$plan_digest" "${GITHUB_SHA:?}" >"$safe/report/seal.json"
git -C "$safe/report" init -q
git -C "$safe/report" add -- '*.json'
git -C "$safe/report" -c user.name=league-runner -c user.email=league-runner@users.noreply.github.com commit -qm 'Seal causal held-out frozen evaluation shard'
ref="refs/heads/eval/g700/draft-freeze-run-$GITHUB_RUN_ID/$cell"
test -z "$(gs -C "$safe/report" ls-remote --heads "$remote" "$ref")"
gs -C "$safe/report" push -q "$remote" "HEAD:$ref"
test "$(gs -C "$safe/report" ls-remote --heads "$remote" "$ref" | cut -f1)" = "$(git -C "$safe/report" rev-parse HEAD)"
printf 'Causal held-out shard sealed privately; no training.\n' >&3
