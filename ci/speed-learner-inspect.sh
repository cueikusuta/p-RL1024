#!/usr/bin/env bash
# Scope: reproduce eight disjoint G1101 shards without any optimizer update or seal.
set -Eeuo pipefail
umask 077
[[ "${GITHUB_REPOSITORY:?}" == cueikusuta/p-RL1024 && "${GITHUB_RUN_ATTEMPT:?}" == 1 ]]
[[ "${GITHUB_REF:?}" == refs/heads/perf/league-private-handoff-synthetic-20261127 ]]
[[ "$#" == 1 && "$1" == ci/longprod-dispatch.json ]]
printf '%s  %s\n' '7d8ebd08c4af8c38bbb7647fba4f33d0881c27887a6047bf8ab08773eaf0e5c2' ci/g700-rich-parallel-launch.txt 'd0fdbf68f61d64db6638c70186464ba62eb57f6626565c5423a2a81a94bdf226' ci/g700-rich-parallel-runner.sh | sha256sum --status -c -
spool="$(mktemp -d "${RUNNER_TEMP:?}/league-rnad-verify.XXXXXXXX")"
trap 'rm -rf -- "$spool"' EXIT
python3 - "$spool" <<'PYBUILD'
from hashlib import sha256
from pathlib import Path
import sys
src=Path("ci/g700-rich-parallel-runner.sh").read_bytes()
assert sha256(src).hexdigest()=="d0fdbf68f61d64db6638c70186464ba62eb57f6626565c5423a2a81a94bdf226"
s=src.decode("utf-8")
cut="\nprepare_args=()\n"
assert s.count(cut)==1
d=Path(sys.argv[1])
tail="\n# Diagnostic only: no relay, optimizer, checkpoint or push code below this line.\n(( first==1100 && end==1101 ))\n[[ \"$old_run\" == 47439138353 && \"$old_commit\" =~ ^[a-f0-9]{40}$ ]]\n[[ \"${DIAG_SPOOL:?}\" == \"$RUNNER_TEMP\"/league-rnad-verify.* && -d \"$DIAG_SPOOL\" && ! -L \"$DIAG_SPOOL\" ]]\nphase=diagnostic-plan\nwork=\"$safe/work/diagnostic-g1100\"\nmkdir -p \"$work/cloud\"\npython \"$drivers/long_state.py\" plan \"$initial\" \"$safe/work/plan.json\" \"$work/plan.json\" 1100 47448735644\npython \"$drivers/speed-priority.py\" \"$work/plan.json\" \"$engine\"\nif [[ \"$role\" == actor ]]; then\n  phase=diagnostic-actor\n  for shard in 8 17 9 14 16 2 11 5; do\n    dest=\"$DIAG_SPOOL/shard-$shard\"\n    [[ ! -e \"$dest\" ]]\n    LEAGUE_SPEED_SHARD=\"$shard\" timeout --kill-after=3s 55s python -u \"$drivers/parallel-prod-actor.py\" \"$work/plan.json\" \"$dest\" 0\n  done\n  printf 'Diagnostic: eight disjoint actor shards simulated locally.\\n' >&3\n  exit 0\nfi\nphase=diagnostic-verifier\npython \"$DIAG_VERIFY\" \"$work/plan.json\" \"$initial/generation-manifest.json\" \"$DIAG_SPOOL\" \"$work\" 3>&3\n"
verifier="import json, os, re, sys\nfrom pathlib import Path\nfrom speed_profile_receive import verify_packet\nplan_path,manifest_path,spool,work=(Path(v) for v in sys.argv[1:])\nplan=json.loads(plan_path.read_bytes()); manifest=json.loads(manifest_path.read_bytes())\nassert plan['generation']==manifest['generation']==1100\nrows={item['task']:item for item in plan['packets']}\nexpected_patterns={'Illegal Actor behavior/magnet probability/value':'actor-probability-or-value','Invalid public versioned battle feature/action tensor':'battle-tensor','Invalid authoritative draft public candidate tensor':'draft-tensor','Invalid canonical public selection 60 candidate contract':'selection-tensor','Incomplete accepted 3-phase timeline':'timeline','Incomplete accepted phase coverage':'phase-coverage','Different accepted action or policy support':'audit-action-policy','Different retained draft support':'audit-draft-policy','Audit provenance differs from accepted match':'audit-provenance'}\naccepted=0; seen=set()\nreport= lambda s: print(s,file=open(3,'w',closefd=False),flush=True)\n(work/'matches').mkdir()\n(work/'detailed').mkdir()\nfor i in (8,17,9,14,16,2,11,5):\n    here=spool/f'shard-{i}'/'packets'\n    receipts=sorted(here.glob('*.json'))\n    assert receipts\n    for rec in receipts:\n        task=rec.stem\n        assert re.fullmatch(r'[a-zA-Z0-9_-]{1,100}',task) and task in rows and task not in seen\n        seen.add(task)\n        try:\n            proof=verify_packet(task,rows[task],manifest,plan,rec.read_bytes(),(here/(task+'.zst')).read_bytes(),work)\n            assert len(proof)==8\n            accepted+=1\n        except ValueError as err:\n            reason='json-decode' if isinstance(err,json.JSONDecodeError) else expected_patterns.get(str(err),'unclassified-value') if type(err) is ValueError else 'unclassified-value'\n            report('Diagnostic: rejected packet category '+reason+'.')\n            sys.exit(9)\nreport(f'Diagnostic: {accepted} packets passed; sample does not reproduce failure.')\n"
compile(verifier,'verify.py','exec')
(d/'runner.sh').write_text(s.split(cut)[0]+tail,encoding='utf-8')
(d/'verify.py').write_text(verifier,encoding='utf-8')
PYBUILD
bash -n "$spool/runner.sh"
export DIAG_SPOOL="$spool" DIAG_VERIFY="$spool/verify.py"
LEAGUE_SPEED_ROLE=actor LEAGUE_SPEED_SHARD=0 timeout --kill-after=3s 245s bash "$spool/runner.sh" rich 0
LEAGUE_SPEED_ROLE=learner LEAGUE_SPEED_SHARD=0 timeout --kill-after=3s 60s bash "$spool/runner.sh" rich 0
