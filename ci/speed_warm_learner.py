import time,os,hashlib,json,traceback
from pathlib import Path
from collections import Counter
import orjson
import torch
import torch.multiprocessing as mp
from scripts.rnad import shared_league_learner as l, shared_league_staging as st, shared_league_parallel as par
_W=None
def init(model,target,magnet,flat,active,spans):
    global _W
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if os.environ.get("LEAGUE_PROD_CPU")=="4":
        from league_probability_precision import install
        install(l)
    _W=model,target,magnet,flat,active,spans
_GRADIENT_FRAME_FILES=('speed_warm_learner.py','shared_league_learner.py','two_player.py','integrated_policy_v1.py')

class GradientRejected(ValueError):
    pass

_REJECTION={
    'Receipt changed':'receipt-hash',
    'Frozen actor Magnet differs from replayed Magnet':'magnet-replay',
    'Cannot skip a phase when training integrated Main':'phase-missing',
    'Nonfinite shared NeuRD/V-trace objective':'objective-nonfinite',
    'Illegal/missing policy or behavior probabilities':'policy-probability',
    'Nonfinite two-player R-NaD target':'target-nonfinite',
    'Invalid target-network value':'value-invalid',
    'Invalid all-legal-action NeuRD vectors':'neurd-shape',
    'Invalid nonfinite NeuRD logits/Q':'neurd-nonfinite',
}

def _safe_rejection(reason):
    if reason in _REJECTION.values():
        return reason
    if isinstance(reason, str) and reason.startswith('policy-boundary:'):
        from league_probability_precision import DIAGNOSTIC_FIELDS
        fields = reason.split(':')
        if len(fields)==3 and fields[1] in ('replay','receipt') and fields[2] in DIAGNOSTIC_FIELDS:
            return reason
    return 'unclassified-value'


def gradient(job):
    try:
        return _gradient(job)
    except ValueError as exc:
        key=_safe_rejection(_REJECTION.get(str(exc),str(exc)))
        frames=tuple((Path(t.filename).name,t.lineno) for t in traceback.extract_tb(exc.__traceback__)
                     if Path(t.filename).name in _GRADIENT_FRAME_FILES)[-5:]
        raise GradientRejected(key,frames) from None

def _gradient(job):
    i,path,role,sha=job
    model,target,magnet,flat,active,spans=_W
    tick=time.monotonic_ns()
    b=Path(path).read_bytes()
    if hashlib.sha256(b).hexdigest()!=sha:raise ValueError('Receipt changed')
    record=orjson.loads(b)
    parsed=time.monotonic_ns()
    model.zero_grad(set_to_none=True)
    loss,ratio=l._match_loss(model,target,magnet,record,role=role)
    forward=time.monotonic_ns()
    (loss/32).backward()
    backward=time.monotonic_ns()
    for j,(p,(x,y)) in enumerate(zip(model.parameters(),spans,strict=True)):
        active[i,j]=p.grad is not None
        if p.grad is not None:flat[i,x:y].copy_(p.grad.reshape(-1))
    return i,float(loss.detach()),ratio,((parsed-tick),(forward-parsed),(backward-forward),time.monotonic_ns()-backward),os.getpid()
def train(root,where,broker,manifest,rows):
    src=Path(l.__file__).read_text()
    profile=[]
    prod=os.environ.get("LEAGUE_PROD_CPU")=="4"
    used_pids=set()
    if prod: assert len(os.sched_getaffinity(0))>=4
    def rep(a,b):
        nonlocal src
        assert src.count(a)==1,a
        src=src.replace(a,b)
    rep('    if any(not x.is_file() for x in paths):\n        raise ValueError("Cannot train on incomplete 20/20 Actor artifact set")',
        '    assert Path(actors).samefile(scratch / "actors")')
    rep('            _atomic_checkpoint(checkpoint_path,ckpt)','            checked_step(checkpoint_path,ckpt)')
    def checked_step(p,ckpt):
        n=ckpt['step']
        broker.completed(n)
        if n==40:broker.wait_for_barrier()
        if n%8==0:l._atomic_checkpoint(p,ckpt)
    roles=Counter(row['role'] for row in rows)
    roles={k:v//64 for k,v in roles.items()}
    def staged(m,paths,verified,**kw):
        assert m==manifest and Path(verified).samefile(where/'actors/_strict_verified_matches')
        return {r['match_id'] for r in rows},rows,roles
    class ExactPool:
        def __init__(self,model,target,magnet,*,workers,vector):
            assert workers==8 and not vector
            self.params=list(model.parameters());spans=[];n=0
            for p in self.params:
                assert p.dtype==torch.float32 and p.is_contiguous()
                spans.append((n,n+p.numel()));n+=p.numel()
            self.spans=spans
            self.flat=torch.empty(32,n).share_memory_()
            self.active=torch.empty(32,len(spans),dtype=torch.bool).share_memory_()
            for m in (model,target,magnet):m.share_memory()
            self.spawn=lambda n:mp.get_context('spawn').Pool(n,initializer=init,initargs=(model,target,magnet,self.flat,self.active,spans))
            self.n=4 if prod else (min(8,len(os.sched_getaffinity(0))) if getattr(broker,'vm_actors_done',True) else 2)
            self.pool=self.spawn(self.n)
        def step_gradients(self,rows):
            assert len(rows)==32 and all(not c for _,_,c in rows)
            begun=time.monotonic_ns()
            t=broker.claim(rows)
            released=time.monotonic_ns()
            if self.n==2 and broker.vm_actors_done:
                self.pool.close();self.pool.join()
                self.n=min(8,len(os.sched_getaffinity(0)));self.pool=self.spawn(self.n)
            try:
                r=sorted(self.pool.map(gradient,t,chunksize=1))
            except GradientRejected as exc:
                reason,frames=exc.args
                reason=_safe_rejection(reason)
                safe_frames=['%s:%d' % (name,line) for name,line in frames
                             if name in _GRADIENT_FRAME_FILES and type(line) is int and line>0]
                print(f'Gradient worker diagnostic: {reason}.'+
                      ''.join(' '+item for item in safe_frames[:5]),flush=True)
                raise
            used_pids.update(row[4] for row in r)
            mapped=time.monotonic_ns()
            assert [row[0] for row in r]==list(range(32))
            for i,flags in enumerate(self.active.tolist()):
                a=[];b=[]
                for enabled,p,(x,y) in zip(flags,self.params,self.spans,strict=True):
                    if not enabled:continue
                    g=self.flat[i,x:y].view_as(p)
                    if p.grad is None:p.grad=g.clone()
                    else:a.append(p.grad);b.append(g)
                if a:torch._foreach_add_(a,b)
            profile.append(([released-begun,mapped-released,time.monotonic_ns()-mapped], [sum(row[3][i] for row in r) for i in range(4)]))
            return [x[1] for x in r],[x[2] for x in r]
        def __enter__(self):return self
        def __exit__(self,k,v,t):
            if k:self.pool.terminate()
            else:self.pool.close()
            self.pool.join()
    st.stage_verified_actors=staged
    par.configured_workers=lambda:8
    par.ParallelGradientPool=ExactPool
    s=dict(vars(l),scratch=where,checked_step=checked_step,__name__='scratch_lowmem')
    exec(compile(src,l.__file__,'exec'),s)
    z=s['learn'](bootstrap=root,actors=where/'actors',out=where/'output',
                 original_draft=root/'original-draft.json',original_selection_js=root/'original-selection-js.json',max_steps=40)
    assert z['optimizer_updates_completed']==40 and len(profile)==40
    (where/'learner-profile.json').write_text(json.dumps(profile))
    if prod:
        assert len(used_pids)==4
        (where/'learner-cpu.json').write_text(json.dumps({'parallel_workers':len(used_pids),'available_vcpus':len(os.sched_getaffinity(0))}))
    return z
