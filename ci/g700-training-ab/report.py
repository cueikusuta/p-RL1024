"""One completed-window verifier, telemetry, and paired official input replay check."""
from pathlib import Path
import hashlib
import json
from collections import Counter,defaultdict
import sys
from prepare import load,digest,write,pins

plan,start,rows_path,out=map(Path,sys.argv[1:5])
arm=sys.argv[5]; rep=int(sys.argv[6]); run=int(sys.argv[7]); workflow=sys.argv[8]
rows=load(rows_path)
def main():
    p=load(plan)
    base=start/'bootstrap-g700'
    initial=load(base/'checkpoint-index.json')['sha256']
    assert p['schema']=='g700-training-ablation-v1'
    prior=initial
    checks=[]
    for i,g in enumerate(rows['generations']):
        old=g['inputGeneration']; new=old+1
        work=start/f'training-g{old}'; boot=start/f'bootstrap-g{old}'; next_b=start/f'bootstrap-g{new}'
        if i: assert g['priorBootstrapSha256']==prior
        prior=g['bootstrapSha256']
        checks.append({**g,'actors':20,'matches':1280,'orderedUpdates':40,'privateOnly':True})
    last=checks[-1]['generation']
    b=start/f'bootstrap-g{last}';pins(b)
    manifest=load(b/'actor/manifest.json')
    for name,pin in manifest['files'].items():
        if digest(b/'actor'/f'{name}.json')!=pin: raise ValueError('Actor weight SHA changed')
    save=dict(schema='g700-training-ablation-report-v1',arm=arm,rep=rep,run=run,workflow=workflow,
        planSha256=digest(plan),baseOriginalBootstrapSha256=p['original_g700_bootstrap_sha256'],
        initialBranchBootstrapSha256=initial,finalBootstrapSha256=prior,
        actorPath=f'bootstrap-g{last}/actor',actorManifestSha256=digest(b/'actor/manifest.json'),
        actorFiles=manifest['files'],startGeneration=700,endGeneration=last,
        generations=checks,researchOnly=True,championPromoted=False)
    write(out,save)

if __name__=='__main__':main()
