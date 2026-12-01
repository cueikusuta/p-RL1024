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
read -r plan_ref plan_commit plan_digest <"$root/ci/g700-near-eval-launch.txt"
[[ "$plan_ref" = eval/g700/near-eval-plan-* && "$plan_commit" =~ ^[a-f0-9]{40}$ && "$plan_digest" =~ ^[a-f0-9]{64}$ ]]
pinned plan "$plan_ref" "$plan_commit"
printf '%s  %s\n' "$plan_digest" "$safe/plan/plan.json" | sha256sum --quiet -c -
python3 - "$safe/plan/plan.json" "$cell" "$safe/pins.tsv" <<'PYPLAN'
import json,re,sys
from pathlib import Path
p=json.loads(Path(sys.argv[1]).read_bytes())
assert p["schema"]=="g700-causal-held-out-v1"
first,n=p["cohort"]['first'],p["cohort"]['pairs']
assert (first,n)==(918460000,1024)
assert p['replicas']==[2,3,4,5] and p['arms']==['control','draft-1x']
rows=[x for x in p['cells'] if x['id']==sys.argv[2]]
assert len(rows)==1
c=rows[0]
a,r,g,o=(c[k] for k in ('arm','replica','generation','opponent'))
assert a in p['arms'] and r in p['replicas'] and g==760
assert o in ('AQ','Basic') and type(r) is int and 0<=r<10 and type(g) is int and 700<=g<=825
assert (a=='frozen-g700')==(g==700)
def valid_spec(s):
 assert re.fullmatch(r"[a-z0-9/-]+",s["ref"]) and re.fullmatch(r"[a-f0-9]{40}",s["commit"])
def hexdigest(s):assert re.fullmatch(r"[a-f0-9]{64}",s)
with open(sys.argv[3],"w") as f:
 print(a,r,g,o,first,n,file=f)
 for k in ('engine','700'):
  x=p['inputs'][k]
  valid_spec(x);hexdigest(x['archive_sha256'])
  print(x['ref'],x['commit'],x['archive_sha256'],file=f)
 hexdigest(p['inputs']['700']['actor_sha256'])
 print(p['inputs']['700']['actor_sha256'],file=f)
 if g>700:
  s=c['input']; valid_spec(s);hexdigest(s['actor_sha256']);hexdigest(s['archive_sha256'])
  assert re.fullmatch(r'lab/g700-training-ab/near-run-[0-9]+/[a-z0-9-]+/g760',s['ref'])
  print(s['ref'],s['commit'],s['actor_sha256'],s['archive_sha256'],file=f)
PYPLAN
{
 read -r arm replica generation opp first pairs
 read -r e_ref e_head e_archive
 read -r b_ref b_head b_archive
 read -r anchor_pin
 if (( generation>700 )); then read -r a_ref a_head donor_pin a_archive; else donor_pin="$anchor_pin"; fi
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
stage=verified-anchor
pinned anchor "$b_ref" "$b_head"
HANDOFF_HTTP_TOKEN="$token" python3 "$root/ci/release_handoff.py" fetch "$safe/g700.tar.gz" "$safe/anchor/input/index.json"
printf '%s  %s\n' "$b_archive" "$safe/g700.tar.gz" | sha256sum --quiet -c -
tar -xzf "$safe/g700.tar.gz" -C "$safe/work" --no-same-owner --no-same-permissions bootstrap-g700/actor
anchor="$safe/work/bootstrap-g700/actor"
donor="$anchor"
stage=verified-donor
if (( generation>700 )); then
  pinned donor "$a_ref" "$a_head"
  HANDOFF_HTTP_TOKEN="$token" python3 "$root/ci/release_handoff.py" fetch "$safe/donor.tar.gz" "$safe/donor/index.json"
  printf '%s  %s\n' "$a_archive" "$safe/donor.tar.gz" | sha256sum --quiet -c -
  mkdir "$safe/new"
  tar -xzf "$safe/donor.tar.gz" -C "$safe/new" --no-same-owner --no-same-permissions "bootstrap-g$generation/actor"
  donor="$safe/new/bootstrap-g$generation/actor"
fi
stage=verified-composition
python3 - "$safe/plan/plan.json" "$root/ci/g700-draft-screen-compose.py" "$root/ci/g700-multipolicy-eval.mjs" <<'PYSHA'
import hashlib,json,sys
from pathlib import Path
p=json.loads(Path(sys.argv[1]).read_bytes())
for key,file in zip(('compose_sha256','evaluator_sha256'),sys.argv[2:]):
 assert hashlib.sha256(Path(file).read_bytes()).hexdigest()==p[key]
PYSHA
python3 "$root/ci/g700-draft-screen-compose.py" "$anchor" "$anchor_pin" "$donor" "$donor_pin" "$generation" "$arm" "$replica" "$safe/work/hybrid"
cp "$safe/work/hybrid/ablation-provenance.json" "$safe/report/"
stage=compute
run_block() {
  local k="$1" n=$((pairs/4))
  local diag="$safe/worker-$k.log"
  if ! node "$root/ci/g700-multipolicy-eval.mjs" "$engine" "$((first+n*k))" "$n" "$safe/report/block-$k.json" 700 "$opp" "$safe/work/hybrid" >"$diag" 2>&1; then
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
ref="refs/heads/eval/g700/near-eval-run-$GITHUB_RUN_ID/$cell"
test -z "$(gs -C "$safe/report" ls-remote --heads "$remote" "$ref")"
gs -C "$safe/report" push -q "$remote" "HEAD:$ref"
test "$(gs -C "$safe/report" ls-remote --heads "$remote" "$ref" | cut -f1)" = "$(git -C "$safe/report" rev-parse HEAD)"
printf 'Causal held-out shard sealed privately; no training.\n' >&3
