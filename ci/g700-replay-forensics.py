"""Compare frozen export snapshots without returning weights or identifiers."""
import hashlib
import json
import sys
from pathlib import Path
a,b,e,o=map(Path,sys.argv[1:])
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
    return json.loads(p.read_bytes())
assert sha(b/'manifest.json')==e.read_text().strip()
ma,mb=(read(x/'manifest.json') for x in (a,b))
assert ma['generation']==mb['generation']==757
assert all(ma[k]==mb[k] for k in ('engine_sha','source_sha'))
fields=('battle','draft','selection','values')
def walk(x,y,c):
    if type(x) is not type(y):
        c['structural_differences']+=1
    elif type(x) is list:
        c['structural_differences']+=abs(len(x)-len(y))
        for p,q in zip(x,y):
            walk(p,q,c)
    elif type(x) is dict:
        c['structural_differences']+=len(x.keys()^y.keys())
        for k in x.keys()&y.keys():
            walk(x[k],y[k],c)
    elif type(x) in (int,float):
        if x!=y:
            c['different_numbers']+=1
            c['max_absolute_difference']=max(c['max_absolute_difference'],abs(x-y))
        c['compared_numbers']+=1
    elif x!=y:
        c['structural_differences']+=1
r={}
for k in fields:
    p,q=(x/f'{k}.json' for x in (a,b))
    assert ma['files'][k]==sha(p) and mb['files'][k]==sha(q)
    c=dict(byte_equal=ma['files'][k]==mb['files'][k],compared_numbers=0,different_numbers=0,
           max_absolute_difference=0,structural_differences=0)
    walk(read(p),read(q),c)
    r[k]=c
out={'schema':'near-replay-actor-forensics-v1','generation':757,'heads':r,
     'metadata_fields_differing':sorted(k for k in (ma.keys()|mb.keys())-{'files'} if ma.get(k)!=mb.get(k))}
o.write_text(json.dumps(out,indent=2)+'\n')
