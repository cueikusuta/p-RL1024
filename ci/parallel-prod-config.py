"""Validate one pinned distributed production window and emit its bounded plan."""
import json, os, re, sys, time
from pathlib import Path

def load(path, require_time=True):
    p=json.loads(Path(path).read_bytes())
    stop_after=p.pop('stop_after',None)
    assert set(p)=={'session','generation','input','input_ref','start','deadline','initial','bytes'}
    s,g,pin,r,st,end,i,b=(p[k] for k in ('session','generation','input','input_ref','start','deadline','initial','bytes'))
    assert s=='1795954095' and re.fullmatch('[a-f0-9]{40}',pin)
    assert all(type(v) is int for v in (g,st,end,i,b)) and 636<=g<1000 and i==600
    assert r==f'ghlong/{s}/g{g}/input' and st==1795954095 and end-st==604800
    rounds=min(6,(g//100+1)*100-g,1000-g)
    # Seal the already computed G672→674 prefix before diagnosing the G674 rejection.
    if stop_after is not None:
        assert (g,stop_after) in ((672,674),(674,675)) and type(stop_after) is int
        rounds=stop_after-g
    assert 0<b<=1865*1024**2
    if require_time: assert st<=time.time()<end-(rounds*330+180)
    return s,g,pin,r,st,end,i,b,rounds

if __name__=='__main__':
    cfg=load(sys.argv[1], sys.argv[2:]!=["cleanup"])
    if len(sys.argv)==3 and sys.argv[2]=='matrix':
        with open(os.environ['GITHUB_OUTPUT'],'a') as out:
            print('width=18',file=out)
            print('shards='+json.dumps(list(range(18)),separators=(',',':')),file=out)
    else:
        print(*cfg)
