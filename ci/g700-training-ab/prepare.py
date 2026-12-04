"""Preserve optimizer, scheduler, target, Magnet and RNG while editing only experiment metadata."""
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import sys

def load(path):
    return json.loads(Path(path).read_bytes())

def digest(path):
    with Path(path).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def write(path,value):
    path.write_text(json.dumps(value,sort_keys=True,separators=(',',':'))+'\n')

def pins(path):
    paths={}
    for line in (path/'file-pins.sha256').read_text().splitlines():
        sha,name=line.split('  ',1); p=path/name
        if not p.resolve().is_relative_to(path.resolve()) or p.is_symlink() or digest(p)!=sha:
            raise ValueError("Unverified original bootstrap file")
        if name in paths: raise ValueError("Duplicate pin")
        paths[name]=sha
    if set(paths)!={str(f.relative_to(path)) for f in path.rglob('*') if f.is_file() and f.name!='file-pins.sha256'}:
        raise ValueError('Unpinned original bootstrap file')

def repin(root):
    (root/'file-pins.sha256').write_text(''.join(f'{digest(f)}  {f.relative_to(root)}\n' for f in sorted(root.rglob('*')) if f.is_file() and f.name!='file-pins.sha256'))

def bootstrap(original,dst,plan,arm,rep,g693=None,g699=None):
    from scripts.rnad import shared_league_contract as c
    import torch
    pins(original)
    m=load(original/'generation-manifest.json')
    if m['generation']!=700 or digest(original/'actor/manifest.json')!=plan['inputs']['700']['actor_sha256']:
        raise ValueError('Not the pinned G700 bootstrap')
    baseline_manifest=c.verify_manifest(m)
    initial=original/'checkpoint-g0.pt'
    index=load(original/'checkpoint-index.json')
    if index['sha256']!=digest(initial) or digest(initial)!=plan['original_g700_bootstrap_sha256']:
        raise ValueError('G700 learner checkpoint mismatch')
    shutil.copytree(original,dst)
    if arm=='history-wide':
        for p in (g693,g699): pins(p)
        add=[(g693/'past'/f'past-g{i}',i) for i in (690,691,692)]
        add += [(g693/'actor',693),(g699/'past/past-g696',696)]
        for src,i in add:
            fam=load(src/'manifest.json')
            if fam['generation']!=i or fam['source_sha']!=m['source_sha'] or fam['engine_sha']!=m['engine_sha']:
                raise ValueError('Historical actor identity mismatched')
            if set(fam['files'])!={'battle','draft','selection','values'}:
                raise ValueError('Historical actor schema mismatched')
            for name,sha in fam['files'].items():
                if digest(src/f'{name}.json')!=sha: raise ValueError('Historical tensor bytes mismatched')
            name=f'past-g{i}'
            shutil.copytree(src,dst/'past'/name)
            m['opponents']['historical'].append({'id':name,'sha256':digest(src/'manifest.json')})
        m['opponents']['historical'].sort(key=lambda z:int(z['id'].removeprefix('past-g')))
        if [z['id'] for z in m['opponents']['historical']]!=[f'past-g{i}' for i in (690,691,692,693,696,697,698,699)]:
            raise ValueError('Unexpected history coverage')
    if rep:
        # Preserve original lexicographic optimizer ordering by using an equal-width shift.
        m['seed_start']+=plan['replicate_seed_offsets'][str(rep)]
    if c.verify_manifest(m)!=baseline_manifest:
        ck=torch.load(initial,map_location='cpu',weights_only=True)
        if ck['manifest_sha256']!=baseline_manifest or ck['step']!=0 or ck['generation']!=700:
            raise ValueError('Checkpoint parent/manifest mismatch')
        ck['manifest_sha256']=c.verify_manifest(m)
        updated=dst/initial.name
        torch.save(ck,updated)
        index['sha256']=digest(updated)
        write(dst/'checkpoint-index.json',index)
        write(dst/'generation-manifest.json',m)
        repin(dst)
    pins(dst)

def next_bootstrap(previous,result,out,arm,*,rich_g2000=False):
    from scripts.rnad import shared_league_handoff as h
    pins(previous)
    ctx=load(previous/'continuation-context.json')
    if ctx['schema']!=h.ARTIFACT_SCHEMA or ctx['new_budget_phase']!='G1000 user-authorized continuation':
        raise ValueError('Wrong input continuation metadata')
    source=Path(h.__file__).read_text()
    if rich_g2000:
        generation=load(previous/'generation-manifest.json')['generation']
        if arm!='rich' or type(generation) is not int or not 1000<=generation<2000:
            raise ValueError('Unapproved rich continuation boundary')
        old='_assert(new_gen <= 1000, "Bounded research generation exceeded")'
        if hashlib.sha256(source.encode()).hexdigest()!='35e541f06345dc2ce11d0d4bdd0df268eca2d3e173a19a0fd884cbc9e9026245' or source.count(old)!=1:
            raise ValueError('Unrecognized pinned handoff engine')
        source=source.replace(old,'_assert(1000 < new_gen <= 2000, "Bounded research generation exceeded")')
    needle='expected_run = 44897382403 if combined else 44318145987'
    if source.count(needle)!=1: raise ValueError('Unexpected handoff continuation boundary')
    source=source.replace(needle,'expected_run = pinned_context["source_run_id"] if context == pinned_context else (44897382403 if combined else 44318145987)')
    if arm=='history-wide':
        for a,b in [
            ('if n>=new_gen-HISTORY_DEPTH:', 'if True:  # keep verified registry candidates, then cap retention below'),
            ('for gen,(src,source_sha) in sorted(all_past.items()):','for gen,(src,source_sha) in sorted(all_past.items())[-8:]:'),
            ('        if gen < new_gen-HISTORY_DEPTH:\n            continue\n',''),
        ]:
            if source.count(a)!=1: raise ValueError('Unexpected history retention boundary')
            source=source.replace(a,b)
    scope=dict(vars(h),pinned_context=ctx,__name__='private_ablation_handoff')
    exec(compile(source,h.__file__,'exec'),scope)
    scope['transition'](previous_bootstrap=previous,previous_result=result,out=out,budget_seconds=ctx['budget_seconds'])
    pins(out)

if __name__=='__main__':
    a=argparse.ArgumentParser()
    s=a.add_subparsers(dest='verb',required=True)
    b=s.add_parser('initial')
    for key in ('original','dst','plan'):b.add_argument(key,type=Path)
    b.add_argument('arm');b.add_argument('rep',type=int)
    b.add_argument('--g693',type=Path);b.add_argument('--g699',type=Path)
    n=s.add_parser('next')
    for key in ('previous','result','out'):n.add_argument(key,type=Path)
    n.add_argument('arm')
    n.add_argument('--rich-g2000',action='store_true')
    o=a.parse_args()
    if o.verb=='initial':
        bootstrap(o.original,o.dst,load(o.plan),o.arm,o.rep,o.g693,o.g699)
    else:
        next_bootstrap(o.previous,o.result,o.out,o.arm,rich_g2000=o.rich_g2000)
