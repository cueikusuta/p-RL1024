"""Prepare crossed historical read pins without writing to any repository."""
import json,re,runpy,sys
from hashlib import sha256
from pathlib import Path
base=Path(__file__).resolve().parent
safe=Path(sys.argv[1])
config=Path(sys.argv[2])
def read(p):
    assert not p.is_symlink() and p.is_file()
    return p.read_bytes()
q=json.loads(read(config))
assert set(q)=={'expected','evaluator'} and len(q['expected'])==2
ep={r['generation']:r for r in q['expected']}
verify=runpy.run_path(str(base/'readonly-plan-gate.py'))['verify']
plans={g:read(safe/('plan-'+str(g))/'plan.json') for g in ep}
e,(iref,ic,ih),esha=verify(plans,ep)
veh=Path(sys.argv[3])
assert sha256(read(veh)).hexdigest()==esha==q['evaluator']
with (safe/'staging.tsv').open('x') as output:
    print('engine',e['ref'],e['commit'],e['archive_sha256'],file=output)
    print('implementation',iref,ic,ih,file=output)
    for g in (1200,1300):
        d=ep[g]['donor']
        print(g,d['ref'],d['commit'],d['archive_sha256'],file=output)
