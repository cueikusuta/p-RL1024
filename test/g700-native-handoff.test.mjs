import test from 'node:test';
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {parsePin,makeApi,sender,executionClaim,proveClaimRunnerIdentity,capacityState} from '../ci/g700-native-handoff.mjs';
const P='cueikusuta/p-RL1024', V='cueikusuta/p-rl1024-handoff-private';
const B='perf/league-private-handoff-synthetic-20261127', W='.github/workflows/g700-rich-parallel.yml';
const sha=(ch,n=40)=>ch.repeat(n), plan=sha('a',64), sha256=s=>createHash('sha256').update(s).digest('hex');
const raw=v=>JSON.stringify(v)+'\n', blob=s=>({content:Buffer.from(s).toString('base64')});
const stored=(status,msg='err')=>Object.assign(Error(msg),{status});
const genRef=n=>'lab/g700-rich/launch-continuous-g'+n+'-a1';
const sRef=(run,n)=>'lab/g700-rich/run-'+run+'/rich-r0/g'+n;
function box(n=1368, options={}){
  const head=sha('1'), t=sha('2'), a=sha('3'), b=sha('4'), reqc=sha('5'), report=sha('6'), jobsRef=sha('7');
  const oldRun=770,runId=771,childId=772,archive={id:234,size:1001,state:'uploaded',digest:'sha256:'+sha('b',64)};
  const req={schema:'g700-rich-production-launch-v1',continuation:'rich-production-g2000-v1',planSha256:plan,end:n,resume:{'rich-r0':{run:oldRun,commit:a,workflow:head,generation:n-1}}};
  const refs=new Map([[B,head],[genRef(n),reqc],[sRef(runId,n),b],[sRef(oldRun,n-1),a]]);
  const names=['plan','prepare','learner','cleanup',...Array.from({length:18},(_,i)=>`actor (${i})`)];
  const completed=names.map(name=>({name,status:'completed',conclusion:'success',run_attempt:1,steps:[{name,conclusion:'success'}]}));
  if(options.missing)completed.find(j=>j.name==='actor (17)').conclusion='cancelled';
  const jobs={total_count:23,jobs:[...completed,{name:'native-next',status:'in_progress',run_attempt:1}]};
  const files=new Map([[reqc,{'launch.json':raw(req)}],[b,{'index.json':raw({generation:n,release_asset:{id:archive.id,sha256:sha('b',64),size:1001}})}]]);
  const previous={generation:n-1,bootstrapSha256:sha('c',64),newManifestSha256:sha('d',64),newModelManifestSha256:sha('e',64)};
  const reportDoc={schema:'g700-rich-production-report-v1',workflow:head,run:runId,arm:'rich',rep:0,researchOnly:true,
    championPromoted:false,planSha256:plan,endGeneration:n,finalBootstrapSha256:sha('f',64),generations:[previous,
      {generation:n,inputGeneration:n-1,priorBootstrapSha256:options.badChain?sha('5',64):previous.bootstrapSha256,
       oldManifestSha256:previous.newManifestSha256,oldModelManifestSha256:previous.newModelManifestSha256,
       bootstrapSha256:sha('f',64),roles:{fixed:{matches:256},historical:{matches:512},self:{matches:512}}}]};
  const trees=new Map([['T'+reqc,[]],['T'+b,[{path:'report.json',size:1400,sha:report}]]]);
  const reqPin=parsePin([genRef(n),reqc,sha256(raw(req))].join(' '));
  const justName='Comprehensive draft 18-actor asynchronous league';
  const run={id:runId,head_sha:head,head_branch:B,head_repository:{full_name:P},path:W,event:'push',status:'in_progress',run_attempt:1,name:justName};
  let writes=[], dispatch=null, seq=10;
  function id(){return (seq++).toString(16).padStart(40,'0');}
  const api=async(repo,method,path,data)=>{
    if(method!=='GET')writes.push([repo,method,path]);
    if(path.startsWith('/git/ref/heads/')){
      const ref=decodeURIComponent(path.slice('/git/ref/heads/'.length));
      if(!refs.has(ref))throw stored(404);
      return {object:{sha:refs.get(ref)}};
    }
    if(path==='/actions/runs/'+runId)return run;
    if(path==='/actions/runs/'+childId)return {...run,id:childId,event:'workflow_dispatch'};
    if(path.startsWith('/actions/runs/'+runId+'/jobs'))return jobs;
    if(path.startsWith('/actions/runs?'))return {total_count:options.busy?2:1,workflow_runs:options.busy?[run,{id:777}]:[run]};
    if(path.startsWith('/contents/')){
      const [file,commit]=path.slice('/contents/'.length).split('?ref=');
      const value=files.get(commit)?.[file];
      if(value===undefined)throw stored(404);
      return blob(value);
    }
    if(path==='/releases/assets/'+archive.id)return options.badArchive?{...archive,digest:'wrong'}:archive;
    if(path.startsWith('/git/commits/')&&method==='GET')return {tree:{sha:'T'+path.split('/').at(-1)}};
    if(path.startsWith('/git/trees/')&&method==='GET')return {tree:trees.get(path.split('/').at(-1))};
    if(path==='/git/blobs/'+report)return blob(raw(reportDoc));
    if(path==='/git/trees'&&method==='POST'){const s=id();trees.set(s,data.tree);return {sha:s};}
    if(path==='/git/commits'&&method==='POST'){
      const s=id(),base=data.parents[0];
      const copy={...files.get(base),...Object.fromEntries(trees.get(data.tree).map(x=>[x.path,x.content]))};
      files.set(s,copy);trees.set('T'+s,[]);return {sha:s};
    }
    if(path==='/git/refs'&&method==='POST'){
      const ref=data.ref.slice('refs/heads/'.length);
      if(refs.has(ref))throw stored(422);
      refs.set(ref,data.sha);return {object:{sha:data.sha}};
    }
    if(path==='/actions/workflows/g700-rich-parallel.yml/dispatches'&&method==='POST'){
      dispatch=data;if(options.timeout)throw stored(504);
      return null;
    }
    throw Error('unknown mock call: '+path);
  };
  return {args:{api,runId,head,pin:reqPin,planDigest:plan},runId,childId,head,api,writes,refs,get dispatch(){return dispatch}};
}
test('native sender dispatches only once and verified child claims execution once', async()=>{
  const b=box();assert.equal(await sender(b.args),'NATIVE_DISPATCH_ACCEPTED');
  assert.equal(b.dispatch.ref,B);assert.equal(b.dispatch.inputs.operation,'advance');
  const pin=parsePin(b.dispatch.inputs.request_pin);assert.equal(pin.generation,1369);
  assert.equal(await sender(b.args),'RECONCILE_EXISTING_CLAIM');
  var opts={api:b.api,runId:b.childId,head:b.head,pin,parentRun:b.runId,planDigest:plan};
  assert.equal(await executionClaim(opts),'NATIVE_EXECUTION_CLAIMED');
  await assert.rejects(executionClaim(opts),/duplicate generation/);
  assert.equal(b.writes.filter(x=>x[2].endsWith('/dispatches')).length,1);
});
test('two simultaneous senders race to exactly one native dispatch',async()=>{
  const b=box();
  assert.deepEqual((await Promise.all([sender(b.args),sender(b.args)])).sort(),['NATIVE_DISPATCH_ACCEPTED','RECONCILE_EXISTING_CLAIM']);
  assert.equal(b.writes.filter(x=>x[2].endsWith('/dispatches')).length,1);
});
test('durable request remains after ambiguous dispatch, retry never writes again',async()=>{
  const x=box(1368,{timeout:true});assert.equal(await sender(x.args),'RECONCILE_AMBIGUOUS_DISPATCH');
  assert.equal(await sender(x.args),'RECONCILE_EXISTING_CLAIM');
  assert.equal(x.writes.filter(call=>call[2].endsWith('/dispatches')).length,1);
});
test('capacity, every 100 and cap 2000 stop with no writes',async()=>{
  for(const [x,state] of [[box(1368,{busy:true}),'CAPACITY_OCCUPIED'],[box(1400),'WAIT_FOR_MILESTONE'],[box(2000),'FINAL_CHECKPOINT']]){
    assert.equal(await sender(x.args),state);assert.equal(x.writes.length,0);
  }
});
test('a bad actor receipt, corrupted archive or prior digest reject before any writes',async()=>{
  for(const [options,re] of [[{missing:true},/training jobs/],[{badArchive:true},/archive/],[{badChain:true},/seal/]]) {
    const x=box(1368,options);await assert.rejects(sender(x.args),re);assert.equal(x.writes.length,0);
  }
});
test('child may not execute under different parent or commit',async()=>{
  const b=box();await sender(b.args);const pin=parsePin(b.dispatch.inputs.request_pin);
  await assert.rejects(executionClaim({api:b.api,runId:b.childId,head:b.head,pin,parentRun:888,planDigest:plan}),/not authorized/);
  await assert.rejects(executionClaim({api:b.api,runId:b.childId,head:sha('9'),pin,parentRun:b.runId,planDigest:plan}),/origin/);
});
test('invalid requests or unsupported repository are blocked and public reads never send a token',async()=>{
  assert.throws(()=>parsePin('evil '+sha('0')+' '+sha('0',64)),/pointer/);
  assert.throws(()=>parsePin(genRef(2001)+' '+sha('0')+' '+sha('0',64)),/pointer/);
  const spy=[];const api=makeApi({GITHUB_TOKEN:'PUBLIC_FAKE_TOKEN',HANDOFF_TOKEN:'PRIVATE_FAKE_TOKEN'},async(u,o)=>{
    spy.push([u,o.headers.Authorization]);return {ok:true,status:204};
  });
  await assert.rejects(api('someone/else','GET','/actions/runs'),/scope/);
  await api(P,'GET','/actions/runs');await api(V,'GET','/git/refs/heads/main');await api(P,'POST','/actions/workflows/g700-rich-parallel.yml/dispatches',{});
  assert.equal(spy[0][1],undefined);assert.equal(spy[1][1],'Bearer PRIVATE_FAKE_TOKEN');
  assert.equal(spy[2][1],'Bearer PUBLIC_FAKE_TOKEN');
});

test('pilot cap stops after the first native child without issuing any next request',async()=>{const x=box(1371);assert.equal(await sender({...x.args,canaryStop:1371}),'NATIVE_CANARY_COMPLETE');assert.equal(x.writes.length,0);});

test('sender authenticates its public read with the existing job-scoped token; HTTP errors redact payload',async()=>{let last;const api=makeApi({GITHUB_TOKEN:'FAKE'},async(u,o)=>{last=o;return {ok:false,status:403}},true);await assert.rejects(api('cueikusuta/p-RL1024','GET','/actions/runs'),{message:'public GET actions HTTP 403'});assert.equal(last.headers.Authorization,'Bearer FAKE');});

test('native claim authenticates only the public Git ref using its existing contents-read token',async()=>{
  const headers=[];
  const get=makeApi({GITHUB_TOKEN:'repo-read',HANDOFF_TOKEN:'handoff'},async(url,{headers:h})=>{
    headers.push([url,h.Authorization]);
    return {ok:true,status:200,json:async()=>({})};
  },false,true);
  await get(P,'GET','/git/ref/heads/'+B);
  await get(P,'GET','/actions/runs/42');
  await get(V,'GET','/git/ref/heads/example');
  assert.deepEqual(headers.map(x=>x[1]),['Bearer repo-read',undefined,'Bearer handoff']);
});

test('running protected claim requires the exact trusted GitHub context and checked-out source',()=>{
  const head=sha('1'),run=772;
  const env={GITHUB_ACTIONS:'true',RUNNER_ENVIRONMENT:'github-hosted',GITHUB_JOB:'prepare',
    GITHUB_REPOSITORY:P,GITHUB_REF:'refs/heads/'+B,GITHUB_WORKFLOW_REF:P+'/'+W+'@refs/heads/'+B,
    GITHUB_SHA:head,GITHUB_WORKFLOW_SHA:head,GITHUB_EVENT_NAME:'workflow_dispatch',
    GITHUB_RUN_ATTEMPT:'1',GITHUB_RUN_ID:String(run)};
  assert.doesNotThrow(()=>proveClaimRunnerIdentity(env,head,run,head));
  for(const k of Object.keys(env))assert.throws(()=>proveClaimRunnerIdentity({...env,[k]:'wrong'},head,run,head),/origin mismatch/,k);
  assert.throws(()=>proveClaimRunnerIdentity(env,sha('2'),run,head),/origin mismatch/);
});

test('live claim succeeds without the denied Actions REST route; atomic anti-duplicate remains',async()=>{
  const b=box();await sender(b.args);
  const pin=parsePin(b.dispatch.inputs.request_pin),runId=b.childId,head=b.head;
  const runner={checkoutHead:head,env:{GITHUB_ACTIONS:'true',RUNNER_ENVIRONMENT:'github-hosted',
    GITHUB_JOB:'prepare',GITHUB_REPOSITORY:P,GITHUB_REF:'refs/heads/'+B,
    GITHUB_WORKFLOW_REF:P+'/'+W+'@refs/heads/'+B,GITHUB_SHA:head,GITHUB_WORKFLOW_SHA:head,
    GITHUB_EVENT_NAME:'workflow_dispatch',GITHUB_RUN_ATTEMPT:'1',GITHUB_RUN_ID:String(runId)}};
  const api=async(repo,method,path,data)=>{
    if(repo===P&&path==='/actions/runs/'+runId)throw Error('forbidden anonymous Actions request');
    return b.api(repo,method,path,data);
  };
  const opts={api,runId,head,pin,parentRun:b.runId,planDigest:plan,runner};
  assert.equal(await executionClaim(opts),'NATIVE_EXECUTION_CLAIMED');
  await assert.rejects(executionClaim(opts),/duplicate generation/);
});

test('a transient incomplete capacity inventory retries reads rather than opening the dispatch gate',async()=>{
  let calls=0;
  const waits=[];
  const state=await capacityState(async()=>{
    const round=Math.floor(calls++/5);
    return round<2?{total_count:1,workflow_runs:[]}:{total_count:1,workflow_runs:[{id:772}]};
  },772,{pause:async m=>waits.push(m)});
  assert.equal(state,'CAPACITY_CLEAR');assert.deepEqual(waits,[400,900]);assert.equal(calls,15);
});
test('a visible other run blocks even if the inventory is partial',async()=>{
  let calls=0;
  const state=await capacityState(async()=>{calls++;return {total_count:55,workflow_runs:[{id:333}]};},
    772,{pause:async()=>{throw Error('unexpected wait')}});
  assert.equal(state,'CAPACITY_OCCUPIED');assert.equal(calls,5);
});
test('missing, inconsistent or invalid inventories all fail closed at the bounded retry cap',async()=>{
  for(const invalid of [null,{total_count:1,workflow_runs:[]},{total_count:1,workflow_runs:[{}]}]){
    let calls=0;
    await assert.rejects(capacityState(async()=>{calls++;return invalid},772,{pause:async()=>{}}),/incomplete capacity snapshot/);
    assert.equal(calls,35);
  }
});
