"""Build an isolated portable controller from the pinned G700-era algorithms."""
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import sys

def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def one(s,a,b):
    if s.count(a)!=1: raise ValueError(f"Unexpected upstream edit boundary: {a}")
    return s.replace(a,b)

def patch(engine,portable,drivers,reference,arm,pins):
    expect={'control','draft-1x','history-wide','priority-off'}
    if arm not in expect: raise ValueError('Invalid arm')
    drivers.mkdir()
    for n,h in pins.items():
        p=reference/n
        if digest(p)!=h: raise ValueError(f'Wrong coordinator file: {n}')
        shutil.copyfile(p,drivers/n)
    controller=drivers/'speed-chain-generation.py'
    s=controller.read_text()
    s=one(s,'        vm_ready_ms=now()','''        with (here/'cloud.log').open('xb') as log:
            cloud=subprocess.Popen([sys.executable,str(home/'parallel-prod-actor.py'),str(planp),str(here/'cloud'),str(epoch)],stdout=log,stderr=log)
        vm_ready_ms=now()''')
    s=one(s,'                status=0','''                status=cloud.poll()
                assert status in (None,0), 'Portable actor failed' ''')
    # Stage replay with the original 4 learner workers, but only after collection/verification
    # completes, so actor and learner parallel pools do not oversubscribe the 4-vCPU runner.
    s=one(s,"if op is None and (status==0 or (available>=4*1024**2 and set(ordered[:32])<=broker.ready.keys())):",
          "if op is None and status==0 and broker.strict is not None:")
    s=s.replace('epoch+850000','epoch+2700000')
    s=one(s,"'production_launched':True","'production_launched':False")
    s=one(s,"'mode':'production-ten-hour-github'","'mode':'g700-isolated-ablation-portable-v1'")
    controller.write_text(s)
    actor=drivers/'parallel-prod-actor.py'
    s=actor.read_text()
    # Packet receipt copies have been sealed. The uncompressed local staging files
    # are not input to the learner, so do not retain them on the runner.
    s=one(s,"        return {'lease':a,'started_epoch_ms':begun,'sealed_epoch_ms':now()}",
          "        shutil.rmtree(job)\n        return {'lease':a,'started_epoch_ms':begun,'sealed_epoch_ms':now()}")
    actor.write_text(s)
    receiver=drivers/'speed_profile_receive.py'
    s=receiver.read_text()
    s=one(s,"        proofs[m['match_id']]=(accepted_sha,audit_sha)",
          """        priority=[r for r in audit['rows'] if r.get('priorityTraining')]
        if priority:
            selected=sum(r.get('action',{}).get('index') == r['priorityTraining']['priorityIndex']
                         for r in priority if isinstance(r.get('action'),dict))
            persist(where/'detailed'/(m['match_id']+'.json'),
                    orjson.dumps({'eligible':len(priority),'said_priority':selected}))
        proofs[m['match_id']]=(accepted_sha,audit_sha)""")
    receiver.write_text(s)
    if arm=='draft-1x':
        p=engine/'scripts/rnad/shared_league_learner.py'
        s=p.read_text()
        p.write_text(one(s,'DRAFT_POLICY_GRADIENT_WEIGHT = 3.0','DRAFT_POLICY_GRADIENT_WEIGHT = 1.0'))
    if arm=='priority-off':
        p=portable/'scripts/rnad/shared_league_actor.mjs'
        s=p.read_text()
        if s.count('priorityBehavior:activeProfile')!=2: raise ValueError('Unexpected priority source')
        p.write_text(s.replace('priorityBehavior:activeProfile','priorityBehavior:false'))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('engine',type=Path);ap.add_argument('portable',type=Path)
    ap.add_argument('drivers',type=Path);ap.add_argument('reference',type=Path)
    ap.add_argument('arm');ap.add_argument('plan',type=Path)
    a=ap.parse_args()
    patch(a.engine,a.portable,a.drivers,a.reference,a.arm,json.loads(a.plan.read_text())['drivers_sha256'])
