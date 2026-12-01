#!/usr/bin/env bash
set -Eeuo pipefail
umask 077
root=$PWD
d=$(mktemp -d)
stage=setup
exec 3>&1 4>&2
trap 'c=$?; if ((c)); then printf "Frozen replay audit failed at %s (exit %d).\n" "$stage" "$c" >&4;fi;rm -rf "$d"' EXIT
exec >"$d/run.log" 2>&1
token="${HANDOFF_TOKEN:?}";unset HANDOFF_TOKEN
[[ "${GITHUB_RUN_ATTEMPT:?}" == 1 && "${GITHUB_RUN_ID:?}" =~ ^[0-9]+$ && "${GITHUB_SHA:?}" =~ ^[a-f0-9]{40}$ ]]
cat >"$d/ask" <<'EOF'
#!/bin/sh
case "$1" in *Username*) echo x-access-token;; *Password*) printf '%s\n' "${HANDOFF_HTTP_TOKEN:?}";; *) exit 1;; esac
EOF
chmod 700 "$d/ask"
remote=https://github.com/cueikusuta/p-rl1024-handoff-private.git
gs(){ GIT_ASKPASS="$d/ask" GIT_TERMINAL_PROMPT=0 HANDOFF_HTTP_TOKEN="$token" git -c credential.helper= -c http.followRedirects=false "$@"; }
pin(){ mkdir "$d/$1";git -C "$d/$1" init -q;gs -C "$d/$1" fetch -q --depth=1 "$remote" "refs/heads/$2";test "$(git -C "$d/$1" rev-parse FETCH_HEAD)" = "$3";git -C "$d/$1" checkout -q --detach FETCH_HEAD; }
stage=plan
read -r ref head hash <ci/g700-replay-forensics-launch.txt
[[ "$ref" =~ ^eval/g700/replay-forensics-plan-[a-z0-9-]+$ && "$head" =~ ^[a-f0-9]{40}$ && "$hash" =~ ^[a-f0-9]{64}$ ]]
pin plan "$ref" "$head"
printf '%s  %s\n' "$hash" "$d/plan/plan.json"|sha256sum -c -
python - "$d/plan/plan.json" "$d/expected" <<'PYPLAN' >"$d/spec"
import json,re,sys
from pathlib import Path
p=json.loads(Path(sys.argv[1]).read_bytes())
assert p['schema']=='near-replay-forensics-plan-v1'
for k,pat,name in [('archived',r'ghprod-par/[0-9]+/verified-[0-9]+','boot-release.json'),('isolated',r'lab/g700-training-ab/near-run-[0-9]+/control-r0/g755','index.json')]:
 x=p[k]
 assert re.fullmatch(pat,x['ref']) and x['name']==name
 assert all(re.fullmatch(fr'[a-f0-9]{{{n}}}',x[f]) for n,f in [(40,'commit'),(64,'archive'),(64,'bootstrap')])
 print(k,x['ref'],x['commit'],x['archive'],x['name'])
Path(sys.argv[2]).write_text(p['archived']['bootstrap']+' '+p['isolated']['bootstrap']+'\n')
PYPLAN
while read -r k ref head hash name; do
 stage="$k"
 pin "$k" "$ref" "$head"
 HANDOFF_HTTP_TOKEN="$token" python ci/release_handoff.py fetch "$d/$k.tar.gz" "$d/$k/$name"
 printf '%s  %s\n' "$hash" "$d/$k.tar.gz"|sha256sum -c -
 mkdir "$d/$k-data"
 tar -xzf "$d/$k.tar.gz" -C "$d/$k-data" --no-same-owner --no-same-permissions bootstrap-g755
done <"$d/spec"
stage=dependencies
python -m pip -q install --index-url https://download.pytorch.org/whl/cpu torch==2.5.1
stage=compare
mkdir "$d/report"
python ci/g700-replay-forensics.py "$d/archived-data/bootstrap-g755" "$d/isolated-data/bootstrap-g755" "$d/expected" "$d/report/report.json"
printf '{"run":%s,"workflow":"%s"}\n' "$GITHUB_RUN_ID" "$GITHUB_SHA" > "$d/report/seal.json"
stage=seal
git -C "$d/report" init -q
git -C "$d/report" add report.json seal.json
git -C "$d/report" -c user.name=league-runner -c user.email=league-runner@users.noreply.github.com commit -qm 'Seal private state comparison without model bytes'
out="refs/heads/eval/g700/replay-forensics-run-$GITHUB_RUN_ID"
gs -C "$d/report" push -q "$remote" "HEAD:$out"
test "$(gs -C "$d/report" ls-remote --heads "$remote" "$out" | cut -f1)" = "$(git -C "$d/report" rev-parse HEAD)"
printf 'Sealed first-update comparison; no training and no model artifacts emitted.\n' >&3
