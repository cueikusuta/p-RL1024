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
[[ "${GITHUB_RUN_ATTEMPT:?}" = 1 && "${GITHUB_RUN_ID:?}" =~ ^[0-9]+$ && "${1:?}" =~ ^g(700|800|1000)-(aq|v2e|basic|g700|g800)$ ]]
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
read -r plan_ref plan_commit plan_digest <"$root/ci/g1000-decline-launch.txt"
[[ "$plan_ref" = eval/g1000/20261201-decline-plan && "$plan_commit" =~ ^[a-f0-9]{40}$ && "$plan_digest" =~ ^[a-f0-9]{64}$ ]]
pinned plan "$plan_ref" "$plan_commit"
printf '%s  %s\n' "$plan_digest" "$safe/plan/plan.json" | sha256sum --quiet -c -
python3 - "$safe/plan/plan.json" "$safe/pins.tsv" "$cell" "$safe/cell.tsv" <<'PYPLAN'
import json,re,sys
p=json.load(open(sys.argv[1]))
assert p["schema"]=="g1000-decline-triangulation-v1" and p["seed_first"]==914110001 and p["pairs"]==1024 and p["shard_workers"]==4
cells=[x for x in p["cells"] if x["id"]==sys.argv[3]]
assert len(cells)==1
a,b=cells[0]["a"],cells[0]["b"]
assert a in (700,800,1000) and (b in ("AQ","V2E","Basic") or b in (700,800,1000) and b!=a)
with open(sys.argv[4],"w") as o: print(a,b,file=o)
with open(sys.argv[2],"w") as out:
 for k in ("engine",str(a),*([str(b)] if type(b) is int else [])):
  v=p["inputs"][k]
  assert re.fullmatch(r"[a-z0-9/-]+",v["ref"]) and re.fullmatch(r"[a-f0-9]{40}",v["commit"]) and re.fullmatch(r"[a-f0-9]{64}",v["archive_sha256"])
  print(k,v["ref"],v["commit"],v["archive_sha256"],file=out)
PYPLAN
read -r a b <"$safe/cell.tsv"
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
python3 - "$safe/plan/plan.json" "$safe/work" "$a" "$b" <<'PY'
import hashlib,json,sys
from pathlib import Path
p=json.load(open(sys.argv[1])); root=Path(sys.argv[2])
for g in [int(x) for x in sys.argv[3:] if x.isdecimal()]:
 m=root/f"bootstrap-g{g}/actor/manifest.json"
 assert hashlib.sha256(m.read_bytes()).hexdigest()==p["inputs"][str(g)]["actor_sha256"]
PY
stage=compute
run_block() {
  local k="$1" first=$((914110001+256*$1))
  node "$root/ci/g1000-decline-eval.mjs" "$engine" "$first" 256 "$safe/report/block-$k.json" "$a" "$b" "$safe/work/bootstrap-g$a/actor" "$safe/work/bootstrap-g$b/actor"
}
pids=()
for k in 0 1 2 3; do (run_block "$k") & pids+=("$!"); done
ok=1
for pid in "${pids[@]}"; do wait "$pid" || ok=0; done
test "$ok" = 1
test "$(find "$safe/report" -maxdepth 1 -type f -name '*.json' | wc -l)" = 4
stage=private-save
printf '{"run":%s,"cell":"%s","plan":"%s","workflow":"%s","workers":4}\n' "$GITHUB_RUN_ID" "$cell" "$plan_digest" "${GITHUB_SHA:?}" >"$safe/report/seal.json"
git -C "$safe/report" init -q
git -C "$safe/report" add -- '*.json'
git -C "$safe/report" -c user.name=league-runner -c user.email=league-runner@users.noreply.github.com commit -qm 'Seal frozen paired evaluation shard'
ref="refs/heads/eval/g1000/decline-run-$GITHUB_RUN_ID/$cell"
test -z "$(gs -C "$safe/report" ls-remote --heads "$remote" "$ref")"
gs -C "$safe/report" push -q "$remote" "HEAD:$ref"
test "$(gs -C "$safe/report" ls-remote --heads "$remote" "$ref" | cut -f1)" = "$(git -C "$safe/report" rev-parse HEAD)"
printf 'Frozen evaluation cell %s sealed privately. Four workers, 2048 matches, no training.\n' "$cell" >&3
