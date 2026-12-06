#!/usr/bin/env bash
set -Eeuo pipefail
umask 077
root="$PWD"
role="${LEAGUE_SPEED_ROLE:?}"
[[ "$role" == actor || "$role" == learner ]]
export LEAGUE_ACTOR_WIDTH=18 LEAGUE_PROD_ROUNDS=1 LEAGUE_WARM_ROUND=1
[[ "${GITHUB_RUN_ATTEMPT:?}" == 1 ]]
test "$(nproc)" -ge 4
p1='' p2=''

lab="$root/ci/g700-training-ab"
near="$lab/near-onset"
started=$SECONDS
safe="$(mktemp -d "${RUNNER_TEMP:?}/g700-training-ab.XXXXXXXX")"
phase=setup
exec 3>&1 4>&2
trap 'code=$?; for p in "$p1" "$p2"; do if [[ -n "$p" ]]; then kill "$p" 2>/dev/null || true; fi; done; if ((code)); then printf "G700 isolated training failed in %s (exit %s); no private data emitted.\n" "$phase" "$code" >&4; fi; rm -rf -- "$safe"' EXIT
exec >"$safe/private.log" 2>&1
[[ "${GITHUB_RUN_ATTEMPT:?}" = 1 && "${GITHUB_RUN_ID:?}" =~ ^[0-9]+$ && "${GITHUB_SHA:?}" =~ ^[a-f0-9]{40}$ ]]
[[ "${1:?}" =~ ^rich$ && "${2:?}" =~ ^0$ ]]
arm="$1"; rep="$2"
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
mapfile -t launch <"$root/ci/g700-rich-parallel-launch.txt"
[[ "${#launch[@]}" == 4 ]]
if [[ "${GITHUB_EVENT_NAME:-}" == workflow_dispatch ]]; then
 [[ "${LEAGUE_REQUEST_PIN:?}" =~ ^lab/g700-rich/launch-continuous-g[0-9]{4}-a1\ [a-f0-9]{40}\ [a-f0-9]{64}$ ]]
 [[ "${LEAGUE_PARENT_RUN:?}" =~ ^[0-9]+$ ]]
 launch[1]="$LEAGUE_REQUEST_PIN"
fi
read -r plan_ref plan_commit plan_digest <<<"${launch[0]}"
read -r request_ref request_commit request_digest <<<"${launch[1]}"
[[ "$plan_ref" =~ ^lab/g700-rich/plan-[a-z0-9-]+$ && "$request_ref" =~ ^lab/g700-rich/launch-[a-z0-9-]+$ ]]
[[ "$plan_commit" =~ ^[a-f0-9]{40}$ && "$request_commit" =~ ^[a-f0-9]{40}$ && "$plan_digest" =~ ^[a-f0-9]{64}$ && "$request_digest" =~ ^[a-f0-9]{64}$ ]]
pinned "$safe/plan-repo" "$plan_ref" "$plan_commit"
pinned "$safe/request-repo" "$request_ref" "$request_commit"
impl="$safe/plan-repo/g700-rich"
plan="$safe/plan-repo/plan.json"
request="$safe/request-repo/launch.json"
printf '%s  %s\n' "$plan_digest" "$plan" "$request_digest" "$request" | sha256sum --quiet -c -
python - "$plan" "$impl" <<'PYVERIFY'
import hashlib,json,sys
from pathlib import Path
p=json.loads(Path(sys.argv[1]).read_bytes())
root=Path(sys.argv[2])
expected={'protocol.py','overlay.py','features.mjs','team.py','migrate.py'}
assert set(p['implementation_sha256'])=={x.name for x in root.iterdir()}==expected
for path,sha in p['implementation_sha256'].items():
    assert hashlib.sha256((root/path).read_bytes()).hexdigest()==sha
PYVERIFY
perf=""
if (( ${#launch[@]} >= 3 )); then
 phase=performance-pin
 read -r perf_ref perf_commit perf_digest <<<"${launch[2]}"
 [[ "$perf_ref" =~ ^lab/g700-rich-perf/plan-[a-z0-9-]+$ && "$perf_commit" =~ ^[a-f0-9]{40}$ && "$perf_digest" =~ ^[a-f0-9]{64}$ ]]
 pinned "$safe/perf" "$perf_ref" "$perf_commit"
 printf '%s  %s\n' "$perf_digest" "$safe/perf/perf-plan.json" | sha256sum --quiet -c -
 python - "$safe/perf" "$plan_digest" <<'PYPERF'
import json,sys,hashlib
from pathlib import Path
root=Path(sys.argv[1])
p=json.loads((root/'perf-plan.json').read_bytes())
assert p['schema']=='g700-rich-speed-deploy-v2' and p['training_plan_sha256']==sys.argv[2]
assert set(p['files'])=={'features.mjs','install.py','reuse_embedding.py','team.py','patch_validation.py','optimize_learner.py'}
assert all(hashlib.sha256((root/'perf'/f).read_bytes()).hexdigest()==sha for f,sha in p['files'].items())
v=p['vm']
assert (v['matches'],v['updates'],v['state_checks'])==(1280,40,8)
assert 0<v['candidate_ms']*5 <= v['base_ms']*4
PYPERF
 perf="$safe/perf/perf"
fi
phase=actor-addon-pin
read -r addon_ref addon_commit addon_digest <<<"${launch[3]}"
[[ "$addon_ref" =~ ^lab/g700-rich-perf/actor-addon-[a-z0-9-]+$ &&
   "$addon_commit" =~ ^[a-f0-9]{40}$ && "$addon_digest" =~ ^[a-f0-9]{64}$ ]]
pinned "$safe/options-addon" "$addon_ref" "$addon_commit"
addon="$safe/options-addon/actor-addon"
printf '%s  %s\n' "$addon_digest" "$addon/addon-plan.json" | sha256sum --quiet -c -
python - "$addon" "$perf_digest" <<'PYADDON'
from pathlib import Path
import hashlib,json,sys
root=Path(sys.argv[1])
p=json.loads((root/'addon-plan.json').read_bytes())
assert p['schema']=='g700-rich-speed-addon-packed-v2'
assert p['requires_v4_plan_sha256']==sys.argv[2]
assert set(p['files'])=={'compact-pipeline.py','frozen-battle-setup.py','native-policy-head.py','battle-input-batch.py'}
assert all(hashlib.sha256((root/f).read_bytes()).hexdigest()==h for f,h in p['files'].items())
v=p['verification']
assert (v['matches'],v['updates'],v['state_checks'])==(1280,40,8)
assert 0<v['candidate_ms']<v['reference_ms']
PYADDON
# Extend only the pilot horizon. Preserve the signed base plan and lineage digest.
python - "$impl/protocol.py" "$request" <<'PYCONT'
import json,sys
from pathlib import Path
p=Path(sys.argv[1])
s=p.read_text()
def replace(old,new):
    global s
    assert s.count(old)==1
    s=s.replace(old,new)
mode=json.loads(Path(sys.argv[2]).read_bytes())['continuation']
lower,limit={'rich-production-g1000-v1':(706,1000),'rich-production-g2000-v1':(1000,2000)}[mode]
replace("assert p['start']<old['generation']<=p['target']", f"assert type(old['generation']) is int and {lower}<=old['generation']<{limit}")
replace("end=min(start+p['horizon'],p['target'])", f"""assert old is not None and {lower}<=start<{limit}
    assert type(q['end']) is int and q.get('continuation')=={mode!r}
    end=start+p['horizon']""")
replace("assert end<=p['target']", f"assert {lower}<end<={limit}")
p.write_text(s)
PYCONT
export PYTHONPATH="$lab"
python "$impl/protocol.py" choose "$plan" "$request" "$arm" "$rep" "$safe/pins.tsv" "$safe/state"
read -r first end old_run old_commit old_workflow <"$safe/state"
mkdir -p "$safe/work" "$safe/report" "$safe/refs"
while read -r kind ref pin sha; do
 phase="input-$kind"
 store="$safe/refs/$kind"
 pinned "$store" "$ref" "$pin"
 case "$kind" in
 engine)
   cat "$store"/input/payload.part-* >"$safe/input.tar.gz"
   members=(engine plan.json priority light-source portable actor-native-overlay.patch);;
 oracle)
   test -d "$store/return/lineage"
   for ((j=first+1;j<=end;j++)); do test -f "$store/return/lineage/g$j.json"; done
   continue;;
 *)
   HANDOFF_HTTP_TOKEN="$token" python "$root/ci/release_handoff.py" fetch "$safe/input.tar.gz" "$store/input/index.json"
   members=("bootstrap-g$kind");;
 esac
 printf '%s  %s\n' "$sha" "$safe/input.tar.gz" | sha256sum --quiet -c -
 if [[ "$kind" == "$first" && -z "$old_run" ]]; then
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
python "$lab/patch.py" "$engine" "$portable" "$drivers" "$safe/reference" control "$plan"
# Restore the verified public G700-era async receive and ordered learner.
# Only mark the result as our isolated execution; don't alter the controller order.
python - "$safe/reference/speed-chain-generation.py" "$drivers/speed-chain-generation.py" <<'PYPIPE'
from pathlib import Path
import sys
s=Path(sys.argv[1]).read_text()
assert s.count("'production_launched':True")==1
s=s.replace("'production_launched':True","'production_launched':False")
s=s.replace("'mode':'production-ten-hour-github'","'mode':'g700-rich-distributed-async-v1'")
Path(sys.argv[2]).write_text(s)
PYPIPE
phase=rich-overlay
if [[ -n "$perf" ]]; then
 python "$impl/overlay.py" "$engine" "$perf/features.mjs" "$perf/team.py"
 python "$impl/overlay.py" "$portable" "$perf/features.mjs" "$perf/team.py"
 python "$perf/install.py" "$safe/work/portable/portable-native/portable-affine.cjs" "$portable/scripts/rnad/draft-deepsets-infer.mjs"
 python "$perf/reuse_embedding.py" "$portable/scripts/rnad/draft-deepsets-infer.mjs" "$portable/scripts/rnad/shared_league_actor.mjs" "$portable/scripts/rnad/draft-rich-features.mjs"
 python "$perf/patch_validation.py" "$engine/scripts/rnad/integrated_policy_v1.py"
 python "$perf/optimize_learner.py" "$engine" "$drivers"
 printf 'Using checked exact comprehensive speed v4.\n' >&3
else
 python "$impl/overlay.py" "$engine" "$impl/features.mjs" "$impl/team.py"
 python "$impl/overlay.py" "$portable" "$impl/features.mjs" "$impl/team.py"
fi
if [[ "$role" == actor ]]; then
 for method in compact-pipeline frozen-battle-setup native-policy-head; do
  python "$addon/$method.py" "$portable"
 done
  python - "$portable/scripts/rnad/shared_league_actor.mjs" <<'PYACTORSUPPORT'
from pathlib import Path
import sys
p=Path(sys.argv[1])
s=p.read_text(encoding="utf-8")
needle="const softmax=softmaxRnad;"
assert s.count(needle)==1 and "function ensureActorPolicySupport" not in s
p.write_text(s.replace(needle,"const RNAD_MIN_SUPPORT = 2 ** -1022;\nfunction ensureActorPolicySupport(policy) {\n  if (!policy.some(x => x < RNAD_MIN_SUPPORT)) return policy;\n  if (policy.some(x => !Number.isFinite(x) || x < 0)) throw new TypeError('Invalid actor policy');\n  const supported = policy.map(x => Math.max(x, RNAD_MIN_SUPPORT));\n  const total = supported.reduce((sum, x) => sum + x, 0);\n  return supported.map(x => x / total);\n}\nconst softmax = logits => ensureActorPolicySupport(softmaxRnad(logits));"),encoding="utf-8")
PYACTORSUPPORT
 printf 'Using checked exact comprehensive actor speed v5.\n' >&3
else
 python "$addon/battle-input-batch.py" "$engine"
 python - "$engine/scripts/rnad/two_player.py" <<'PYTARGETGUARDS'
from pathlib import Path
import hashlib,sys
p=Path(sys.argv[1])
b=p.read_bytes()
assert hashlib.sha256(b).hexdigest()=="a205bd94b8117968ce4003997f9cb339051fa9078178e49136f31cef1e7108db"
s=b.decode()
def rep(a,b):
    global s
    assert s.count(a)==1
    s=s.replace(a,b)
rep('import torch\n','import math\nimport torch\n')
rep('    vhat = [0.0, 0.0]','''    limit = torch.finfo(torch.get_default_dtype()).max
    def is_finite_scalar(value):
        # Preserve the default-dtype narrowing check at extreme magnitudes.
        return math.isfinite(value) and (
            abs(value) <= limit or bool(torch.isfinite(torch.tensor(value)))
        )

    vhat = [0.0, 0.0]''')
rep('''            not torch.isfinite(pi).all() or not torch.isfinite(magnet).all() or
            torch.any(pi <= 0) or torch.any(magnet <= 0) or''',
'''            # NaN/nonpositive entries fail strict positivity; +inf fails
            # the unchanged normalization check below.
            not torch.all(pi > 0) or not torch.all(magnet > 0) or''')
rep('''        if not (torch.isfinite(torch.tensor(v)) and
                abs(v) < 1e6):''',
'''        if not (abs(v) < 1e6 and is_finite_scalar(v)):''')
rep('''        if not torch.isfinite(q).all() or not torch.isfinite(
            torch.tensor(value_target)):''',
'''        if not torch.isfinite(q).all() or not is_finite_scalar(value_target):''')
compile(s,str(p),"exec")
assert hashlib.sha256(s.encode()).hexdigest()=="5c3f1c87f9eb90053c502841e92633b804615c31d87455c487d3d5bdcbcbbc6e"
p.write_bytes(s.encode())
PYTARGETGUARDS
 python - "$drivers/league_probability_precision.py" <<'PYLEARNERSUPPORT'
from pathlib import Path
import sys
p=Path(sys.argv[1])
s=p.read_text(encoding="utf-8")
old="        return _widened_if_positive(torch.softmax(logits, -1, dtype=torch.float64))"
new="        wide = torch.softmax(logits, -1, dtype=torch.float64)\n        tiny = torch.finfo(torch.float64).tiny\n        # Preserve ordinary rows and existing float64-positive fallbacks verbatim.\n        # Subnormal probabilities can make the inverse ratio overflow as well.\n        if torch.any(wide < tiny):\n            supported = wide.clamp_min(tiny)\n            wide = supported / supported.sum(dim=-1, keepdim=True)\n        return _widened_if_positive(wide)"
assert s.count(old)==1 and s.count("torch.count_nonzero(ordinary) != ordinary.numel()")==2
s=s.replace(old,new)
compile(s,str(p),"exec")
p.write_text(s,encoding="utf-8")
PYLEARNERSUPPORT
 printf 'Using checked exact comprehensive target scalar guards.\n' >&3
 printf 'Using checked exact comprehensive packed Battle replay.\n' >&3
fi
export LEAGUE_RUNTIME="$safe/work" PYTHONPATH="$engine:$drivers:$lab" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 LEAGUE_PROD_CPU=4
export LEAGUE_SPEED_SHARD="${LEAGUE_SPEED_SHARD:-0}"
export RNAD_LEARNER_BACKEND=parallel RNAD_PARALLEL_VECTOR=0 RNAD_PREP_CODEC=orjson RNAD_PREP_FAST_JSON=1 RNAD_LEARNER_JSON_CODEC=orjson
cd "$engine"
phase=checkpoint-prep
prior_report="$safe/previous/report.json"
initial="$safe/work/bootstrap-g$first"
if [[ -n "$old_run" ]]; then
 phase=checkpoint-ref
 pinned "$safe/previous" "lab/g700-rich/run-$old_run/$arm-r$rep/g$first" "$old_commit"
 phase=checkpoint-download
 HANDOFF_HTTP_TOKEN="$token" python - "$root/ci" "$safe/resume.tar.gz" "$safe/previous/index.json" 3>&3 <<'PYRESUME'
import http.client, sys, time, urllib.error
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from release_handoff import ensure_private, fetch
import json
dest,meta=map(Path,sys.argv[2:])
pin=json.loads(meta.read_bytes())['release_asset']
for attempt in range(3):
    try:
        ensure_private()
        fetch(dest,pin)
        break
    except urllib.error.HTTPError as exc:
        if exc.code not in {404,408,429,500,502,503,504} or attempt==2:
            raise
        code=exc.code
    except (urllib.error.URLError,TimeoutError,ConnectionError,http.client.IncompleteRead):
        if attempt==2:
            raise
        code='transport'
    with open(3,'w',closefd=False) as log:
        print(f"Retrying verified checkpoint read (attempt {attempt+2}/3; {code}).",file=log,flush=True)
    time.sleep(2**attempt)
PYRESUME
 phase=checkpoint-extract
 tar -xzf "$safe/resume.tar.gz" -C "$safe/work" --no-same-owner --no-same-permissions "bootstrap-g$first"
 rm -- "$safe/resume.tar.gz"
 phase=checkpoint-verify
 python "$impl/protocol.py" resume "$plan" "$prior_report" "$initial" "$arm" "$rep" "$old_run" "$old_workflow" "$first"
 if ((first==end)); then
  printf 'Previously sealed target verified. No additional training needed.\n' >&3
  exit 0
 fi
else
 python "$near/initial.py" "$plan" "$safe/work" "$safe/original/bootstrap-g$first" "$initial" "$arm" "$rep"
 phase=rich-migration
 python "$impl/migrate.py" "$initial"
fi
# Only a resume, one verified trial generation. No official production lineage writes.
[[ -n "$old_run" ]]
(( first>=706 && end==first+1 && end<=2000 ))
prepare_args=()
upload_mode=upload
if (( first>=1000 )); then
 prepare_args=(--rich-g2000)
 upload_mode=upload-rich-g2000
fi
relay="$root/ci/g700-rich-parallel-relay.py"
[[ "$LEAGUE_RELAY_RELEASE_ID" =~ ^[1-9][0-9]{3,15}$ ]]
printf '%s  %s
' b1bc0267315d7b3a1f11095e3ae0c38ad7e227a652ff31263ddbcbc3d796ec45 "$root/ci/parallel-prod-relay.py" | sha256sum --quiet -c -
mkdir "$safe/generations"
await_both() {
 local done='' c=0 who=unknown
 wait -n -p done "$p1" "$p2" || c=$?
 if [[ "${done:-}" == "$p1" ]]; then
  who=first
  if ((c==0)); then wait "$p2" || { c=$?; who=second; }; fi
 elif [[ "${done:-}" == "$p2" ]]; then
  who=second
  if ((c==0)); then wait "$p1" || { c=$?; who=first; }; fi
 fi
 if ((c)); then
  printf 'Rich %s %s subprocess failed (exit %d).\n' "$role" "$who" "$c" >&4
  grep -E '^((Relay diagnostic: [A-Za-z_-]+ HTTP [0-9]+ line [0-9]+)|(Speed controller diagnostic: [A-Za-z]+( [A-Za-z0-9_-]+[.]py:[0-9]+){1,6}))$' "$safe/private.log" >&4 || true
  if [[ "$role" == learner && "$who" == second ]] && grep -Eq '^Speed controller diagnostic: GradientRejected( |$)' "$safe/private.log"; then
   LC_ALL=C awk 'index($0,"Gradient worker diagnostic:") {
    seen++
    if ($0 ~ /^Gradient worker diagnostic: (receipt-hash|magnet-replay|phase-missing|objective-nonfinite|policy-probability|target-nonfinite|value-invalid|neurd-shape|neurd-nonfinite)[.]( (speed_warm_learner|shared_league_learner|two_player|integrated_policy_v1)[.]py:[0-9]+)*$/) {
      if (NF <= 9) category=$4
      sub(/[.]$/, "", category)
    }
  }
  END { if (seen == 1 && category != "") print "Gradient rejection category: " category }' "$safe/private.log" >&4 || true
  fi
  return "$c"
 fi
 p1='' p2=''
}
for ((g=first;g<end;g++)); do
 remaining=$((4200-(SECONDS-started)))
 if ((remaining<380 && g>first)); then
  printf 'Stopped before time limit; resume from latest privately sealed checkpoint.\n' >&3
  break
 fi
 ((remaining>300))
 gen_limit=$((remaining-90))
 phase="train-$g"
 input="$safe/work/bootstrap-g$g"
 work="$safe/work/training-g$g"
 next="$safe/work/bootstrap-g$((g+1))"
 mkdir -p "$work/cloud"
 python "$drivers/long_state.py" plan "$input" "$safe/work/plan.json" "$work/plan.json" "$g" "$GITHUB_RUN_ID"
 python "$drivers/speed-priority.py" "$work/plan.json" "$engine"
 if [[ "$role" == actor ]]; then
  phase=simulate-and-upload
  timeout --kill-after=4s 300s python -u "$drivers/parallel-prod-actor.py" "$work/plan.json" "$work/cloud" 0 &
  p1=$!
  HANDOFF_TOKEN="$token" python -u "$relay" upload "$work/cloud" "$work/plan.json" "$LEAGUE_SPEED_SHARD" &
  p2=$!
  await_both
  python - "$work/cloud/work-result.json" >&3 <<'PYCPU'
import json,sys
z=json.load(open(sys.argv[1]))
assert z['parallel_workers']==4 and z['available_vcpus']>=4
print("Rich actor completed with 4 parallel workers.")
PYCPU
  exit 0
 fi
 phase=receive-and-learn
 HANDOFF_TOKEN="$token" python -u "$relay" receive "$work/cloud" "$work/plan.json" &
 p1=$!
 timeout --kill-after=4s 420s python -u "$drivers/speed-chain-generation.py" "$work" "$input" &
 p2=$!
 await_both
 python - "$work/result.json" "$work/learner-cpu.json" >&3 <<'PYTIME'
import json,sys
v,c=[json.load(open(p)) for p in sys.argv[1:]]
assert c['parallel_workers']==4 and c['available_vcpus']>=4
t=v['optimizer_events']; assert len(t)==40
start,bar=v['dispatch_ms'],v['strict_barrier_ms']
print(f"Rich async timeline: {int(v['active_elapsed_s'])} s compute, first update {(t[0]['updated_ms']-start)/1000:.1f} s, all receipts {(bar-start)/1000:.1f} s, {sum(x['updated_ms']<bar for x in t)} updates before final receipt, 4 learner workers.")
PYTIME
 phase="verify-$g"
 python "$lab/prepare.py" next "$input" "$work/output" "$next" "$arm" "${prepare_args[@]}"
 printf '%s  %s\n' 9e88c742e52c9f7ab30cdf3a1651ef0e5787e98da33205fdc95a2297eee0dc19 "$lab/verify_generation.py" | sha256sum --quiet -c -
 cat >"$safe/verify-generation-ordered.py" <<'PYORDEREDSEAL'
"""Summarize strictly verified train receipts; no individual matches leave scratch."""
from pathlib import Path
from collections import Counter,defaultdict
import math
import hashlib
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import orjson
import sys
from prepare import load,write,digest

def verify_one(task):
    work,key,role,accepted,opponent=task
    raw=(work/'matches'/f'{key}.json').read_bytes()
    row=orjson.loads(raw)
    assert hashlib.sha256(raw).hexdigest()==accepted and row['match_id']==key and row['completed'] is True
    assert row['opponent_sha256']==opponent
    seat=row['learner_seat']
    aux=work/'detailed'/f'{key}.json'
    priority=load(aux) if aux.is_file() else None
    drafts=[]
    for e in row['events']:
        if role!='self' and e['actor']!=seat:continue
        if e['phase']!='draft':continue
        pi=e['policy_pi']
        drafts.append((max(pi),sum(p*math.log(p) for p in pi if p)))
    return role,int(row['winner']==seat),priority,drafts

def main():
    from scripts.rnad import shared_league_contract as c
    boot,work,child,old_lineage,destination=map(Path,sys.argv[1:6])
    a=load(boot/'generation-manifest.json')
    old=a['generation']; new=old+1
    b=load(child/'generation-manifest.json')
    result=load(work/'result.json')
    proof=load(work/'strict.json')
    idx=load(work/'output'/f'generation{new}-index.json')
    cp=work/'output'/f'checkpoint-g{new}.pt'
    ix=load(child/'checkpoint-index.json')
    assert proof['accepted']==proof['audits']==1280 and proof['roles']==20 and len(proof['pairs'])==1280
    assert result['generation']==old and result['production_launched'] is False and result['actual_ordered_updates']==40
    assert b['generation']==new and idx['full_checkpoint_sha256']==ix['prior_generation_checkpoint_sha256']==digest(cp)
    assert ix['sha256']==digest(child/'checkpoint-g0.pt')
    replay=None
    if old_lineage.is_file():
        reference=load(old_lineage)
        assert reference['inputGeneration']==old and reference['generation']==new
        ref=reference['pairVerification']['pairs']
        amt=sum(p[0]==ref.get(k,[''])[0] for k,p in proof['pairs'].items())
        replay={'officialMatchIdSetMatches':set(ref)==set(proof['pairs']),'acceptedBytesMatched':amt,
                'acceptedBytesExpected':1280,'officialControlCheckpointSha256':reference['checkpointSHA256'],
                'fullCheckpointSerializationMatched':digest(cp)==reference['checkpointSHA256']}
    telemetry={n:Counter() for n in ("self","historical","fixed")}
    tasks=[]
    for key,(accepted,audit) in proof["pairs"].items():
        i=int(key.split('-')[1].removeprefix('a'))
        role,opp=c._opponent(a,i)
        tasks.append((work,key,role,accepted,opp["sha256"]))
    with ProcessPoolExecutor(max_workers=4,mp_context=get_context("spawn")) as pool:
        # Ordered reduction preserves all of the original floating additions.
        for role,won,priority,drafts in pool.map(verify_one,tasks,chunksize=4):
            z=telemetry[role]
            z["matches"]+=1
            z["designated_seat_wins"]+=won
            if priority is not None:
                z["priority_eligible_decisions"]+=priority["eligible"]
                z["priority_chosen_decisions"]+=priority["said_priority"]
            for mass,entropy in drafts:
                z["draft_decisions"]+=1
                z["draft_top_mass_sum"]+=mass
                z["draft_policy_entropy_sum"]-=entropy
    roles={role:dict(z,draft_top_mass_mean=z['draft_top_mass_sum']/z['draft_decisions'],
                        draft_entropy_mean=z['draft_policy_entropy_sum']/z['draft_decisions']) for role,z in telemetry.items()}
    assert [roles[k]['matches'] for k in ('self','historical','fixed')]==[512,512,256]
    write(destination,{'inputGeneration':old,'generation':new,
        'oldModelManifestSha256':digest(boot/'actor/manifest.json'),
        'newModelManifestSha256':digest(child/'actor/manifest.json'),
        'priorBootstrapSha256':digest(boot/'checkpoint-g0.pt'),'bootstrapSha256':ix['sha256'],
        'trainedCheckpointSha256':digest(cp),'oldManifestSha256':c.verify_manifest(a),
        'newManifestSha256':c.verify_manifest(b),'roles':roles,'historical':a['opponents']['historical'],
        'learnerElapsedSeconds':result['active_elapsed_s'],'officialReplay':replay})


if __name__=="__main__":
    main()
PYORDEREDSEAL
 printf '%s  %s\n' 1eeda23e00592f8d113c456412548048f3f2c5a4483ce5f8c000c5a12dd37966 "$safe/verify-generation-ordered.py" | sha256sum --quiet -c -
 python "$safe/verify-generation-ordered.py" "$input" "$work" "$next" "$safe/refs/oracle/return/lineage/g$((g+1)).json" "$safe/generations/g$((g+1)).json"
 printf 'Checked exact shard records with four ordered checkpoint verification workers.\n' >&3
 rm -rf -- "$work"
 phase="seal-report-$((g+1))"
 sealed=$((g+1))
 pack="$safe/final-g$sealed.tar.gz"
 report="$safe/report-g$sealed"
 mkdir "$report"
 python "$impl/protocol.py" report "$plan" "$prior_report" "$initial" "$next" "$safe/generations" "$report/report.json" "$arm" "$rep" "$GITHUB_RUN_ID" "$GITHUB_SHA"
 phase="seal-archive-$sealed"
 tar -czf "$pack" -C "$safe/work" "bootstrap-g$sealed"
 phase="seal-upload-$sealed"
 session="9877201700"
 HANDOFF_HTTP_TOKEN="$token" python "$root/ci/release_handoff.py" "$upload_mode" "$pack" "$session" "$sealed" "$safe/asset-g$sealed.json" "$GITHUB_RUN_ID"
 phase="seal-index-$sealed"
 python - "$safe/asset-g$sealed.json" "$report/index.json" "$sealed" <<'PYINDEX'
from pathlib import Path
import json,sys
p=Path(sys.argv[1])
Path(sys.argv[2]).write_text(json.dumps({'generation':int(sys.argv[3]),'release_asset':json.loads(p.read_bytes())})+'\n')
PYINDEX
 git -C "$report" init -q
 git -C "$report" add -- report.json index.json
 git -C "$report" -c user.name=league-runner -c user.email=league-runner@users.noreply.github.com commit -qm 'Seal private near-onset checkpoint and verified report'
 ref="refs/heads/lab/g700-rich/run-$GITHUB_RUN_ID/$arm-r$rep/g$sealed"
 test -z "$(gs -C "$report" ls-remote --heads "$remote" "$ref")"
 phase="seal-ref-$sealed"
 gs -C "$report" push -q "$remote" "HEAD:$ref"
 test "$(gs -C "$report" ls-remote --heads "$remote" "$ref" | cut -f1)" = "$(git -C "$report" rev-parse HEAD)"
 rm -- "$pack"
 if ((g>first)); then rm -rf -- "$input"; fi
 printf 'Sealed isolated G%s privately, 1280 validated matches and 40 ordered updates. No promotion.\n' "$sealed" >&3
done
