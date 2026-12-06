#!/usr/bin/env bash
set +x
set -Eeuo pipefail
umask 077
unset GIT_TRACE GIT_TRACE_PACKET GIT_TRACE_CURL GIT_TRACE2 GIT_TRACE2_EVENT GIT_TRACE2_PERF GIT_CURL_VERBOSE BASH_XTRACEFD || :
[[ "${GITHUB_REPOSITORY:?}" = cueikusuta/p-RL1024 && "${GITHUB_REF:?}" = refs/heads/perf/league-private-handoff-synthetic-20261127 && "${GITHUB_RUN_ATTEMPT:?}" = 1 ]]
root="$PWD"
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
[[ "$(git rev-parse HEAD)" = "${GITHUB_SHA:?}" ]]
safe="$(mktemp -d "${RUNNER_TEMP:?}/league-draft-aa.XXXXXXXX")"
exec 3>&1 4>&2
trap 'rc=$?; trap - EXIT; rm -rf -- "$safe" || rc=1; if ((rc)); then printf "AA_FAIL\n" >&4; else printf "AA_PASS\n" >&3; fi; exit "$rc"' EXIT
exec >"$safe/log" 2>&1
token="${HANDOFF_TOKEN:?}"; unset HANDOFF_TOKEN
(
exec 3>&- 4>&-
cat >"$safe/askpass" <<'ASK'
#!/bin/sh
case "$1" in
  *Username*) echo x-access-token;;
  *Password*) printf '%s\n' "${HANDOFF_HTTP_TOKEN:?}";;
  *) exit 1;;
esac
ASK
chmod 700 "$safe/askpass"
remote=https://github.com/cueikusuta/p-rl1024-handoff-private.git
pinned() {
 local label="$1" ref="$2" sha="$3"
 [[ "$label" =~ ^[a-z0-9-]+$ && "$ref" =~ ^[a-zA-Z0-9/-]+$ && "$sha" =~ ^[a-f0-9]{40}$ ]]
 git check-ref-format "refs/heads/$ref"
 mkdir "$safe/$label"
 git -C "$safe/$label" init -q
 GIT_ASKPASS="$safe/askpass" GIT_TERMINAL_PROMPT=0 HANDOFF_HTTP_TOKEN="$token" \
  git -C "$safe/$label" -c credential.helper= -c http.followRedirects=false fetch -q --depth=1 "$remote" "refs/heads/$ref"
 [[ "$(git -C "$safe/$label" rev-parse FETCH_HEAD)" = "$sha" ]]
 git -C "$safe/$label" checkout -q --detach FETCH_HEAD
}
pointer="$root/ci/g1300-draft-aa-launch.txt"
read -r private_ref plan_commit config_sha extra <"$pointer"
[[ "$private_ref" = eval/g1300/draft-aa-preflight-v1 && "$plan_commit" =~ ^[a-f0-9]{40}$ && "$config_sha" =~ ^[a-f0-9]{64}$ && -z "$extra" ]]
[[ "$(wc -l <"$pointer")" = 1 ]]
pinned authority "$private_ref" "$plan_commit"
config="$safe/authority/config.json"
printf '%s  %s\n' "$config_sha" "$config" | sha256sum --quiet -c -
python3 - "$config" >"$safe/plans.tsv" <<'PY'
import json,re,sys
from pathlib import Path
p=json.loads(Path(sys.argv[1]).read_bytes())
r=p['expected']
assert len(r)==2 and {x['generation'] for x in r}=={1200,1300}
for a in r:
 g=a['generation']; ref,c,h=a['plan']
 assert ref==f'eval/g700/milestone-plan-g{g}-g2000-a1' and re.fullmatch(r'[a-f0-9]{40}',c) and re.fullmatch(r'[a-f0-9]{64}',h)
 print(g,ref,c,h)
PY
while read -r g ref c digest; do
 pinned "plan-$g" "$ref" "$c"
 printf '%s  %s\n' "$digest" "$safe/plan-$g/plan.json" | sha256sum --quiet -c -
done <"$safe/plans.tsv"
evaluator="$root/ci/g700-multipolicy-eval.mjs"
python3 "$script_dir/stage-verified.py" "$safe" "$config" "$evaluator"
mkdir "$safe/work"
while read -r label ref c digest; do
 case "$label" in
  engine)
   pinned engine "$ref" "$c"
   cat "$safe"/engine/input/payload.part-* >"$safe/engine.tar.gz"
   printf '%s  %s\n' "$digest" "$safe/engine.tar.gz" | sha256sum --quiet -c -
   tar -xzf "$safe/engine.tar.gz" -C "$safe/work" --no-same-owner --no-same-permissions engine
   engine="$safe/work/engine"
   [[ "$(git -C "$engine" rev-parse HEAD)" = 52db2cf0367579ee7f9b097a404649cdad47e903 ]]
   [[ -z "$(git -C "$engine" status --porcelain --untracked-files=no)" ]]
   ;;
  implementation)
   pinned implementation "$ref" "$c"
   printf '%s  %s\n' "$digest" "$safe/implementation/plan.json" | sha256sum --quiet -c -
   ;;
  1200|1300)
   pinned "donor-$label" "$ref" "$c"
   HANDOFF_HTTP_TOKEN="$token" python3 "$root/ci/release_handoff.py" fetch "$safe/donor-$label.tar.gz" "$safe/donor-$label/index.json"
   printf '%s  %s\n' "$digest" "$safe/donor-$label.tar.gz" | sha256sum --quiet -c -
   tar -xzf "$safe/donor-$label.tar.gz" -C "$safe/work" --no-same-owner --no-same-permissions "bootstrap-g$label/actor"
   ;;
  *) exit 1;;
 esac
done <"$safe/staging.tsv"
unset token
impl="$safe/implementation/g700-rich"
python3 - "$safe/implementation/plan.json" "$impl" <<'PY'
import hashlib,json,sys
from pathlib import Path
p=json.loads(Path(sys.argv[1]).read_bytes())
d=Path(sys.argv[2])
for name in ('overlay.py','features.mjs','team.py'):
 assert hashlib.sha256((d/name).read_bytes()).hexdigest()==p['implementation_sha256'][name]
PY
python3 "$impl/overlay.py" "$engine" "$impl/features.mjs" "$impl/team.py"
node "$script_dir/runner-entry.mjs" "$safe" "$config" "$evaluator" "$engine"
)
