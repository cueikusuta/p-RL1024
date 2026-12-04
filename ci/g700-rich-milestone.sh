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
read -r plan_ref plan_commit plan_digest <"$root/ci/g700-rich-milestone-launch.txt"
[[ "$plan_ref" = eval/g700/milestone-plan-* && "$plan_commit" =~ ^[a-f0-9]{40}$ && "$plan_digest" =~ ^[a-f0-9]{64}$ ]]
pinned plan "$plan_ref" "$plan_commit"
printf '%s  %s\n' "$plan_digest" "$safe/plan/plan.json" | sha256sum --quiet -c -
python3 - "$safe/plan/plan.json" "$cell" "$safe/pins.tsv" <<'PYPLAN'
import json,re,sys
from pathlib import Path
p=json.loads(Path(sys.argv[1]).read_bytes())
assert p['schema']=='g700-rich-milestone-eval-v1'
assert p['cohort']=={'first':918560000,'pairs_per_slice':1024,'slices':4}
generation=p['generation']
assert type(generation) is int and 700<=generation<=2000 and generation%100==0
n=p['cohort']['pairs_per_slice']
assert len(p['cells'])==8 and {x['id'] for x in p['cells']}=={f'{o}-s{i}' for o in ('aq','basic') for i in range(4)}
rows=[x for x in p['cells'] if x['id']==sys.argv[2]]
assert len(rows)==1
c=rows[0]
arm,g,o=(c[k] for k in ('arm','generation','opponent'))
assert g==generation and arm==('anchor' if g==700 else 'rich') and o in ('AQ','Basic')
block=c['slice']
assert type(block) is int and 0<=block<4 and c['id']==f'{o.lower()}-s{block}'
first=p['cohort']['first']+n*block
if g==700 and block==0:
 print('reuse-anchor',file=open(sys.argv[3],"w"))
 raise SystemExit(0)
def spec(s,pattern):
 assert re.fullmatch(pattern,s['ref']) and re.fullmatch(r'[a-f0-9]{40}',s['commit'])
 assert re.fullmatch(r'[a-f0-9]{64}',s['archive_sha256'])
 return (s['ref'],s['commit'],s['archive_sha256'])
with open(sys.argv[3],"w") as f:
 print(arm,g,o,first,n,file=f)
 print(*spec(p['engine'],r'bench20/[0-9]+/input'),file=f)
 print(*spec(c['input'],fr'lab/g700-rich/run-[0-9]+/rich-r0/g{g}' if arm=='rich' else fr'ghlong/[0-9]+/g{g}/input'),file=f)
 print(c['input'].get('actor_sha256','-'),file=f)
 print(*p['implementation'],file=f)
PYPLAN
if [[ "$(head -n1 "$safe/pins.tsv")" == reuse-anchor ]]; then
 printf 'Reused exactly sealed G700 comparison slice.\n' >&3
 exit 0
fi
{
 read -r arm generation opp first pairs
 read -r e_ref e_head e_archive
 read -r a_ref a_head a_archive
 read -r donor_pin
 read -r code_ref code_head code_plan_digest
} < "$safe/pins.tsv"
[[ "$code_ref" = lab/g700-rich/plan-* && "$code_head" =~ ^[a-f0-9]{40}$ && "$code_plan_digest" =~ ^[a-f0-9]{64}$ ]]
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
index="$safe/donor/input/index.json"
if [[ "$arm" == rich ]]; then index="$safe/donor/index.json"; fi
HANDOFF_HTTP_TOKEN="$token" python3 "$root/ci/release_handoff.py" fetch "$safe/donor.tar.gz" "$index"
printf '%s  %s\n' "$a_archive" "$safe/donor.tar.gz" | sha256sum --quiet -c -
tar -xzf "$safe/donor.tar.gz" -C "$safe/work" --no-same-owner --no-same-permissions "bootstrap-g$generation/actor"
donor="$safe/work/bootstrap-g$generation/actor"
actual="$(sha256sum "$donor/manifest.json" | cut -d' ' -f1)"
if [[ "$donor_pin" != - ]]; then test "$actual" = "$donor_pin"; fi
stage=verified-evaluator
pinned implementation "$code_ref" "$code_head"
printf '%s  %s\n' "$code_plan_digest" "$safe/implementation/plan.json" | sha256sum --quiet -c -
impl="$safe/implementation/g700-rich"
python3 - "$safe/implementation/plan.json" "$impl" "$safe/plan/plan.json" "$root/ci/g700-multipolicy-eval.mjs" <<'PYVERIFY'
import hashlib,json,sys
from pathlib import Path
crc=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
p=json.loads(Path(sys.argv[1]).read_bytes());root=Path(sys.argv[2])
assert json.loads(Path(sys.argv[3]).read_bytes())['evaluator_sha256']==crc(sys.argv[4])
for path in ('overlay.py','features.mjs','team.py'):
    assert crc(root/path)==p['implementation_sha256'][path]
PYVERIFY
python3 "$impl/overlay.py" "$engine" "$impl/features.mjs" "$impl/team.py"
printf '{"evaluator_manifest":"%s","archive":"%s","arm":"%s","opponent":"%s","generation":%s,"engine_pin":"%s"}\n' "$actual" "$a_archive" "$arm" "$opp" "$generation" "$e_head" >"$safe/report/ablation-provenance.json"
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
ref="refs/heads/eval/g700/milestone-run-$GITHUB_RUN_ID/$cell"
test -z "$(gs -C "$safe/report" ls-remote --heads "$remote" "$ref")"
gs -C "$safe/report" push -q "$remote" "HEAD:$ref"
test "$(gs -C "$safe/report" ls-remote --heads "$remote" "$ref" | cut -f1)" = "$(git -C "$safe/report" rev-parse HEAD)"
printf 'Milestone evaluation slice sealed privately; no training.\n' >&3
