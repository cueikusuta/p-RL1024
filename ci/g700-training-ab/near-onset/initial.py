"""Verify an archived bootstrap and derive exactly one experimental intervention."""
import shutil
import sys
from pathlib import Path
from prepare import digest, load, pins, repin, write

PARTS={'battle','draft','selection','values'}

def actor(path,g,m):
    a=load(path/'manifest.json')
    assert a['generation']==g and a['source_sha']==m['source_sha'] and a['engine_sha']==m['engine_sha']
    assert set(a['files'])==PARTS
    assert all(digest(path/f'{k}.json')==h for k,h in a['files'].items())
    return digest(path/'manifest.json')

def prepare(plan,work,original,end,arm,rep):
    from scripts.rnad.shared_league_contract import verify_manifest
    import torch
    g=plan['start']
    pins(original)
    m=load(original/'generation-manifest.json')
    idx=load(original/'checkpoint-index.json')
    c=original/'checkpoint-g0.pt'
    key=digest(c)
    assert idx['generation']==m['generation']==g and idx['completed_steps']==0
    assert idx['sha256']==key==plan['originalBootstrapSha256']
    assert actor(original/'actor',g,m)==m['main_sha256']==plan['inputs'][str(g)]['actor_sha256']
    prev=verify_manifest(m)
    ck=torch.load(c,map_location='cpu',weights_only=True)
    assert ck['step']==0 and ck['generation']==g and ck['manifest_sha256']==prev and ck['main_sha256']==m['main_sha256']
    assert not ck['training_match_ids']
    assert set(('model','target','magnet','optimizer','scheduler','torch_rng','python_rng'))<=ck.keys()
    hist=m['opponents']['historical']
    assert [r['id'] for r in hist]==[f'past-g{i}' for i in range(g-3,g)]
    for i,r in zip(range(g-3,g),hist):
        assert actor(original/'past'/r['id'],i,m)==r['sha256']
    shutil.copytree(original,end)
    if arm=='history-wide':
        verified=set()
        for label_generation,k in sorted(plan['historySources'].items(),key=lambda row:int(row[0])):
            i=int(label_generation)
            boot=work/f'bootstrap-g{k}'
            if k not in verified:
                pins(boot)
                verified.add(k)
            hm=load(boot/'generation-manifest.json')
            assert hm['generation']==k and hm['engine_sha']==m['engine_sha'] and hm['source_sha']==m['source_sha']
            label=f'past-g{i}'
            src=(boot/'actor') if i==k else (boot/'past'/label)
            sha=actor(src,i,m)
            expected=hm['main_sha256'] if i==k else next(x['sha256'] for x in hm['opponents']['historical'] if x['id']==label)
            assert sha==expected
            shutil.copytree(src,end/'past'/label)
            hist.append({'id':label,'sha256':sha})
        hist.sort(key=lambda x:int(x['id'].removeprefix('past-g')))
    m['seed_start']+=plan['replicate_seed_offsets'][str(rep)]
    after=verify_manifest(m)
    if after!=prev:
        ck['manifest_sha256']=after
        torch.save(ck,end/c.name)
        idx['sha256']=digest(end/c.name)
        write(end/'checkpoint-index.json',idx)
        write(end/'generation-manifest.json',m)
        repin(end)
    pins(end)

if __name__=='__main__':
    p,w,o,d=map(Path,sys.argv[1:5]);prepare(load(p),w,o,d,sys.argv[5],int(sys.argv[6]))
