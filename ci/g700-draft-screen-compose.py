"""Freeze selection/battle at G700; permit only the isolated draft transplant."""
import argparse,hashlib,json,re
from pathlib import Path
import shutil

PIN_SOURCE='52db2cf0367579ee7f9b097a404649cdad47e903'
PIN_ENGINE='ea81165993110ee9fb3a09dcb97c6708c0d7397b'
FILES=('draft','selection','battle','values')
def read(p):return json.loads(p.read_bytes())
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):p.write_text(json.dumps(x,sort_keys=True,separators=(',',':'))+'\n')
def verified(root,gen,want):
    m=read(root/'manifest.json')
    assert re.fullmatch('[a-f0-9]{64}',want) and digest(root/'manifest.json')==want
    assert (m['schema'],m['generation'],m['source_sha'],m['engine_sha'])==('rnad-integrated-policy-actor-bundle-v1',gen,PIN_SOURCE,PIN_ENGINE)
    assert tuple(sorted(m['files']))==tuple(sorted(FILES))
    for x in FILES:assert digest(root/(x+'.json'))==m['files'][x]
    return m

def main():
    p=argparse.ArgumentParser()
    p.add_argument('base',type=Path);p.add_argument('base_pin');p.add_argument('donor',type=Path);p.add_argument('donor_pin');p.add_argument('generation',type=int)
    p.add_argument('arm',choices=['frozen-g700','control','draft-1x','history-wide','priority-off','archived'])
    p.add_argument('replica',type=int);p.add_argument('output',type=Path)
    a=p.parse_args()
    assert a.replica>=0 and a.generation>=700
    b=verified(a.base,700,a.base_pin);d=verified(a.donor,a.generation,a.donor_pin)
    if a.arm=='frozen-g700':assert a.donor_pin==a.base_pin and a.generation==700
    else:assert a.generation>700
    # Only schema compatibility and actual serialized heads, not guessed IDs.
    keys=('schema','architecture','feature_width')
    x,y=(read(q/'draft.json') for q in (a.base,a.donor))
    assert all(x[k]==y[k] for k in keys)
    v,w=(read(q/'values.json') for q in (a.base,a.donor))
    assert v['schema']==w['schema'] and v['tensors'].keys()==w['tensors'].keys()
    k=[k for k in v['tensors'] if k.startswith('draft_value.')]
    assert k
    for n in k:
        assert v['tensors'][n]['shape']==w['tensors'][n]['shape']
        v['tensors'][n]=w['tensors'][n]
    out=a.output;out.mkdir()
    for n in ('draft','selection','battle'):
        src=a.donor if n=='draft' else a.base
        shutil.copyfile(src/(n+'.json'), out/(n+'.json'))
    if a.arm!='frozen-g700':
        b['policy_id']=v['policy_id']=f'ablation-{a.arm}-r{a.replica}-g{a.generation}'
        write(out/'values.json',v)
        b['files']={'draft':d['files']['draft'],'selection':b['files']['selection'],'battle':b['files']['battle'],'values':digest(out/'values.json')}
        write(out/'manifest.json',b)
    else:
        shutil.copyfile(a.base/'values.json',out/'values.json')
        shutil.copyfile(a.base/'manifest.json',out/'manifest.json')
    hybrid_pin=digest(out/'manifest.json')
    verified(out,700,hybrid_pin)
    write(out/'ablation-provenance.json',{'arm':a.arm,'replica':a.replica,'generation':a.generation,'anchor':a.base_pin,'donor':a.donor_pin,'evaluator_manifest':hybrid_pin})

if __name__=='__main__':main()
