"""Validation and reporting shared by fresh starts, checkpoint seals and resumes."""
import re
import sys
from pathlib import Path
from prepare import digest,load,pins,write

ARMS=('control','draft-1x','history-wide','priority-off')
SCHEMA='g700-near-onset-plan-v1'
REPORT='g700-near-onset-report-v1'

def pin(x,n):
    return isinstance(x,str) and re.fullmatch(fr'[0-9a-f]{{{n}}}',x) is not None

def system(p,cell):
    assert p['schema']==SCHEMA and type(p['start']) is int and 700<=p['start']<766
    old_plan=p['arms']==list(ARMS) and p['replicate_seed_offsets']=={'0':0,'1':1000000}
    new_plan=(p['start'],p['target'])==(754,760) and p['arms']==list(ARMS[:2]) and p['replicate_seed_offsets']=={str(i):1000000*i for i in range(2,6)}
    assert old_plan or new_plan
    assert type(p['horizon']) is int and 1<=p['horizon']<=6
    g=p['start']
    assert type(p['target']) is int and p['target']<=766 and 1<=p['target']-g<=12
    assert pin(p['originalBootstrapSha256'],64)
    assert len(p['historySources'])==5
    older={int(i) for i in p['historySources']}
    assert len(older)==5 and all(g-20<=i<=g-4 for i in older)
    assert all(type(k) is int and int(i)<=k<=int(i)+3 and k<g for i,k in p['historySources'].items())
    start=p['start']
    sources=['engine']
    old=cell
    if old is None:
        sources+=[str(g)]
    else:
        assert type(old['run']) is int and 0<old['run']<2**53
        assert p['start']<old['generation']<=p['target']
        assert pin(old['workflow'],40) and pin(old['commit'],40)
        start=old['generation']
    return start,sources

def choose(plan,request,arm,rep,pins_out,state_out):
    p=load(plan);q=load(request)
    assert q['schema']=='g700-near-onset-launch-v1' and q['planSha256']==digest(plan)
    assert arm in p['arms'] and str(rep) in p['replicate_seed_offsets']
    old=q.get('resume',{}).get(f'{arm}-r{rep}')
    start,src=system(p,old)
    g=p['start']
    if old is None and arm=='history-wide':
        src+=list(dict.fromkeys(str(x) for x in p['historySources'].values()))
    if arm=='control' and rep==0 and 'oracle' in p['inputs']:src+=['oracle']
    if old is None: assert pin(p['inputs'][str(g)]['actor_sha256'],64)
    lines=[]
    for key in src:
        row=p['inputs'][key]
        prefix='bench20/' if key=='engine' else 'ghlong/'
        assert re.fullmatch(fr'{prefix}[0-9]+/(?:g[0-9]+/)?input',row['ref'])
        assert pin(row['commit'],40) and pin(row['archive_sha256'],64)
        if key.isdigit(): assert row['ref'].endswith(f'/g{key}/input')
        lines.append(' '.join((key,row['ref'],row['commit'],row['archive_sha256'])))
    pins_out.write_text('\n'.join(lines)+'\n')
    end=min(start+p['horizon'],p['target'])
    vals=[start,end]
    if old: vals+=[old['run'],old['commit'],old['workflow']]
    state_out.write_text(' '.join(map(str,vals))+'\n')

def resume(plan,report_file,boot,arm,rep,run,workflow,g):
    from scripts.rnad.shared_league_contract import verify_manifest
    import torch
    p=load(plan);q=load(report_file)
    assert q['schema']==REPORT and q['planSha256']==digest(plan)
    assert q['startGeneration']==p['start'] and q['baseOriginalBootstrapSha256']==p['originalBootstrapSha256']
    assert len(q['generations'])==g-p['start']
    assert (q['arm'],q['rep'],q['run'],q['workflow'],q['endGeneration'])==(arm,rep,run,workflow,g)
    assert q['researchOnly'] is True and q['championPromoted'] is False
    pins(boot)
    m=load(boot/'generation-manifest.json')
    a=load(boot/'actor/manifest.json')
    idx=load(boot/'checkpoint-index.json')
    sha=digest(boot/'checkpoint-g0.pt')
    assert m['generation']==a['generation']==idx['generation']==g
    assert idx['completed_steps']==0 and idx['sha256']==q['finalBootstrapSha256']==sha
    assert m['main_sha256']==q['actorManifestSha256']==digest(boot/'actor/manifest.json')
    assert q['actorFiles']==a['files'] and q['actorPath']==f'bootstrap-g{g}/actor'
    assert a['files'].keys()=={'battle','draft','selection','values'}
    assert all(digest(boot/'actor'/f'{k}.json')==v for k,v in a['files'].items())
    depth=8 if arm=='history-wide' else 3
    base=p['start']
    candidates=list(range(base-3,g))
    if arm=='history-wide': candidates+=list(map(int,p['historySources']))
    assert [x['id'] for x in m['opponents']['historical']]==[f'past-g{i}' for i in sorted(candidates)[-depth:]]
    ck=torch.load(boot/'checkpoint-g0.pt',map_location='cpu',weights_only=True)
    assert ck['generation']==g and ck['step']==0 and not ck['training_match_ids'] and ck['is_champion'] is False
    assert ck['manifest_sha256']==verify_manifest(m) and ck['main_sha256']==m['main_sha256']
    assert set(('model','target','magnet','optimizer','scheduler','torch_rng','python_rng'))<=ck.keys()

def report(plan,old_report,source,boot,rows,out,arm,rep,run,workflow):
    p=load(plan); latest=[load(x) for x in sorted(rows.glob('g*.json'))]
    prior=load(old_report) if old_report.is_file() else None
    g=p['start']
    original=digest(source/'checkpoint-g0.pt') if prior is None else prior['initialBranchBootstrapSha256']
    all_rows=(prior['generations'] if prior else [])+latest
    last=original
    for i,row in enumerate(all_rows,g):
        assert (row['inputGeneration'],row['generation'],row['priorBootstrapSha256'])==(i,i+1,last)
        last=row['bootstrapSha256']
    end=g+len(all_rows)
    assert end<=p['target']
    pins(boot)
    a=load(boot/'actor/manifest.json')
    assert a['generation']==end and digest(boot/'checkpoint-g0.pt')==last
    assert a['files'].keys()=={'battle','draft','selection','values'}
    assert all(digest(boot/'actor'/f'{k}.json')==v for k,v in a['files'].items())
    write(out,dict(schema=REPORT,arm=arm,rep=rep,run=run,workflow=workflow,
        planSha256=digest(plan),baseOriginalBootstrapSha256=p['originalBootstrapSha256'],
        initialBranchBootstrapSha256=original,finalBootstrapSha256=last,
        actorPath=f'bootstrap-g{end}/actor',actorManifestSha256=digest(boot/'actor/manifest.json'),
        actorFiles=a['files'],startGeneration=g,endGeneration=end,
        generations=all_rows,researchOnly=True,championPromoted=False))

if __name__=='__main__':
    op,*a=sys.argv[1:]
    if op=='choose':
        choose(Path(a[0]),Path(a[1]),a[2],int(a[3]),*map(Path,a[4:]))
    elif op=='resume':
        resume(*map(Path,a[:3]),a[3],int(a[4]),int(a[5]),a[6],int(a[7]))
    else:
        assert op=='report'
        report(*map(Path,a[:6]),a[6],int(a[7]),int(a[8]),a[9])
