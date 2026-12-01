"""Summarize strictly verified train receipts; no individual matches leave scratch."""
from pathlib import Path
from collections import Counter,defaultdict
import math
import orjson
import sys
from prepare import load,write,digest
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
telemetry={n:Counter() for n in ('self','historical','fixed')}
for key,(accepted,audit) in proof['pairs'].items():
    f=work/'matches'/f'{key}.json'
    raw=f.read_bytes()
    row=orjson.loads(raw)
    assert digest(f)==accepted and row['match_id']==key and row['completed'] is True
    i=int(key.split('-')[1].removeprefix('a')); role,opp=c._opponent(a,i)
    z=telemetry[role];z['matches']+=1;z['designated_seat_wins']+=int(row['winner']==row['learner_seat'])
    assert row['opponent_sha256']==opp['sha256']
    seat=row['learner_seat']
    aux=work/'detailed'/f'{key}.json'
    if aux.is_file():
        arow=load(aux)
        z['priority_eligible_decisions']+=arow['eligible']
        z['priority_chosen_decisions']+=arow['said_priority']
    for e in row['events']:
        if role!='self' and e['actor']!=seat:continue
        if e['phase']!='draft':continue
        pi=e['policy_pi']
        z['draft_decisions']+=1
        z['draft_top_mass_sum']+=max(pi)
        z['draft_policy_entropy_sum']-=sum(p*math.log(p) for p in pi if p)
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
