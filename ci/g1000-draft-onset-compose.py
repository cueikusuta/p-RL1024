"""Create a disposable actor from exact, schema-compatible frozen heads."""
from hashlib import sha256
from pathlib import Path
import json,sys
root,mask,plan_path=Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3])
assert mask in ('700700','800700','1000700','800800')
draft_gen,base=map(int,(mask[:-3],mask[-3:]))
p=json.loads(plan_path.read_bytes())
keys=('draft','selection','battle')
fields={"draft":("schema","architecture","feature_width"),
        "selection":("schema","engine_sha","public_actor_vocabulary"),
        "battle":("schema","feature_schema","state_features","action_features","hidden")}
def load(f): return json.loads(f.read_bytes())
def sha(f): return sha256(f.read_bytes()).hexdigest()
def dump(f,x):f.write_text(json.dumps(x,sort_keys=True,separators=(',',':'))+'\n')
models={g:root/f'bootstrap-g{g}'/'actor' for g in (700,800,1000)}
ms={g:load(d/'manifest.json') for g,d in models.items()}
for g,d in models.items():
 m=ms[g]
 assert sha(d/'manifest.json')==p['inputs'][str(g)]['actor_sha256']
 assert m['generation']==g and m['source_sha']==p['engine_source'] and m['engine_sha']==p['engine_sha']
 assert m['schema']=='rnad-integrated-policy-actor-bundle-v1' and set(m['files'])==set(keys)|{'values'}
 for k,digest in m['files'].items():assert sha(d/(k+'.json'))==digest
for k in keys:
 a,b=(load(models[g]/(k+'.json')) for g in (base,draft_gen))
 assert all(a[f]==b[f] for f in fields[k])
 if k=='battle':assert a['feature_schema']=='rnad-three-phase-features-v6'
if draft_gen==base:
 path=root/'hybrid'
 path.symlink_to(models[base],target_is_directory=True)
 sys.exit(0)
target=root/'hybrid'
target.mkdir()
gs={k:draft_gen if k=='draft' else base for k in keys}
m=ms[base]
value=load(models[base]/'values.json')
donor=load(models[draft_gen]/'values.json')
assert value['schema']==donor['schema'] and value['tensors'].keys()==donor['tensors'].keys()
m['policy_id']=value['policy_id']='frozen-phase-factorial-v1-'+mask
for k in keys:
 source=models[gs[k]]/(k+'.json')
 t=target/source.name
 t.write_bytes(source.read_bytes())
 m['files'][k]=donor_pin=sha(t)
 assert donor_pin==sha(source)
 if k=='draft':
  selected=[n for n in donor['tensors'] if n.startswith(k+'_value.')]
  assert selected
  for n in selected:value['tensors'][n]=donor['tensors'][n]
dump(target/'values.json',value)
m['files']['values']=sha(target/'values.json')
dump(target/'manifest.json',m)
