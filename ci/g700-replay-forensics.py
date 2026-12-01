"""Compare state exactly without exporting tensors, policy content, or individual games."""
from __future__ import annotations
import hashlib
import json
from collections import Counter
from pathlib import Path
import sys

import torch

a,b,o,out=map(Path,sys.argv[1:])
def read(p):
    return json.loads(p.read_bytes())
def digest(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def visit(x,y,counts):
    if type(x) is not type(y):
        counts['different_type']+=1
    elif isinstance(x,torch.Tensor):
        counts['tensor_total']+=1
        if x.shape==y.shape and x.dtype==y.dtype:
            xb=x.contiguous().reshape(-1).view(torch.uint8)
            yb=y.contiguous().reshape(-1).view(torch.uint8)
            counts['tensor_exact']+=int(torch.equal(xb,yb))
        else:
            counts['tensor_schema_diff']+=1
    elif isinstance(x,dict):
        counts['missing_keys']+=len(x.keys()^y.keys())
        for k in x.keys()&y.keys():
            visit(x[k],y[k],counts)
    elif isinstance(x,(list,tuple)):
        counts['sequence_length_diff']+=int(len(x)!=len(y))
        for xx,yy in zip(x,y):
            visit(xx,yy,counts)
    else:
        counts['scalar_total']+=1
        counts['scalar_exact']+=int(x==y)
p,q=(read(z/'checkpoint-index.json') for z in (a,b))
ma,mb=(read(z/'generation-manifest.json') for z in (a,b))
aa,ab=(read(z/'actor/manifest.json') for z in (a,b))
assert all(x['generation']==755 for x in (p,q,ma,mb,aa,ab))
assert all(x['completed_steps']==0 for x in (p,q))
assert p['sha256']==o.read_text().split()[0]
assert q['sha256']==o.read_text().split()[1]
assert p['sha256']==digest(a/'checkpoint-g0.pt') and q['sha256']==digest(b/'checkpoint-g0.pt')
keys=('battle','draft','selection','values')
assert set(aa['files'])==set(ab['files'])==set(keys)
for z,m,am in ((a,ma,aa),(b,mb,ab)):
    assert digest(z/'actor/manifest.json')==m['main_sha256']
    assert all(digest(z/'actor'/f'{k}.json')==am['files'][k] for k in keys)
x,y=(torch.load(z/'checkpoint-g0.pt',map_location='cpu',weights_only=True) for z in (a,b))
assert all(z['step']==0 and z['generation']==755 for z in (x,y))
diff={}
for k in ('model','target','magnet','optimizer','scheduler','torch_rng','python_rng'):
    c=Counter()
    visit(x[k],y[k],c)
    diff[k]=dict(c)
r={
  'schema':'near-replay-forensics-v1','generation':755,
  'checkpoint_bytes_same':p['sha256']==q['sha256'],
  'state_comparison':diff,
  'actor_heads_exact':{k:aa['files'][k]==ab['files'][k] for k in keys},
  'actor_manifest_diff_fields':sorted(k for k in aa.keys()|ab.keys() if aa.get(k)!=ab.get(k)),
  'generation_manifest_diff_fields':sorted(k for k in ma.keys()|mb.keys() if ma.get(k)!=mb.get(k)),
  'seed_start_same':ma['seed_start']==mb['seed_start'],
  'opponent_pools_same':ma['opponents']==mb['opponents'],
}
out.write_text(json.dumps(r,indent=2,sort_keys=True)+'\n')
