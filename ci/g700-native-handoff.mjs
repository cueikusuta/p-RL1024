import {createHash} from 'node:crypto';
import {execFileSync} from 'node:child_process';
import {readFile} from 'node:fs/promises';

const REPO='cueikusuta/p-RL1024';
const STORE='cueikusuta/p-rl1024-handoff-private';
const BRANCH='perf/league-private-handoff-synthetic-20261127';
const FILE='.github/workflows/g700-rich-parallel.yml';
const LAUNCH='ci/g700-rich-parallel-launch.txt';
const JOBS=['plan','prepare','learner','cleanup',...Array.from({length:18},(_,i)=>'actor ('+i+')')];
const STOP=2000;
const fail=message=>{throw Error(message);};
const requireTrue=(pred,msg)=>{if(!pred)fail(msg);};
const hex=(v,n)=>typeof v==='string'&&v.length===n&&/^[a-f0-9]+$/.test(v);
const hash=s=>createHash('sha256').update(s).digest('hex');
const compact=v=>JSON.stringify(v)+'\n';
const bodyOf=r=>Buffer.from(r.content.replace(/\s/g,''),'base64');
const digestBlob=r=>hash(bodyOf(r));
const normalizeRef=r=>r.split('/').map(encodeURIComponent).join('/');
const positiveInt=v=>Number.isSafeInteger(v)&&v>0;
const readJson=async(api,repo,path,commit)=>JSON.parse(bodyOf(
  await api(repo,'GET','/contents/'+path+'?ref='+commit)));
const getRef=async(api,repo,ref)=>api(repo,'GET','/git/ref/heads/'+normalizeRef(ref));
const leaseConflict=err=>err?.status===422||err?.status===409;
const noRef=err=>err?.status===404;

export function parsePin(line){
  const m=typeof line==='string'&&line.match(/^(lab\/g700-rich\/launch-continuous-g(\d{4})-a([12])) ([a-f0-9]{40}) ([a-f0-9]{64})$/);
  requireTrue(m&&Number(m[2])>=1001&&Number(m[2])<=STOP,'invalid launch pointer');
  return {ref:m[1],generation:Number(m[2]),attempt:Number(m[3]),commit:m[4],digest:m[5]};
}

export function makeApi(env, fetchImpl=globalThis.fetch, publicAuthenticatedReads=false, publicAuthenticatedGitReads=false){
  requireTrue(!env.GITHUB_API_URL||env.GITHUB_API_URL==='https://api.github.com','unexpected GitHub API origin');
  return async(repo,method,path,data)=>{
    requireTrue(repo===REPO||repo===STORE,'repository outside handoff scope');
    requireTrue(/^\/[a-z]/.test(path)&&!path.includes('..'),'unexpected API path');
    const token=repo===STORE?env.HANDOFF_TOKEN:env.GITHUB_TOKEN;
    const anonymous=repo===REPO&&method==='GET'&&!publicAuthenticatedReads&&
      !(publicAuthenticatedGitReads&&path.startsWith('/git/'));
    requireTrue(anonymous||(typeof token==='string'&&token.length>0),'handoff token unavailable');
    const r=await fetchImpl('https://api.github.com/repos/'+repo+path,{method,
      redirect:'error',signal:AbortSignal.timeout(method==='GET'?40000:20000),
      headers:{...(anonymous?{}:{Authorization:'Bearer '+token}),Accept:'application/vnd.github+json',
        'Content-Type':'application/json','X-GitHub-Api-Version':'2022-11-28'},...(data===undefined?{}:{body:JSON.stringify(data)})});
    if(!r.ok){const tag=path.split('/')[1];const groups=['actions','git','contents','releases'];const e=Error((repo===REPO?'public':'handoff')+' '+method+' '+(groups.includes(tag)?tag:'other')+' HTTP '+r.status);e.status=r.status;throw e;}
    return r.status===204?null:r.json();
  };
}

export async function loadRequest(api,pin,planDigest){
  const [ref,file]=await Promise.all([getRef(api,STORE,pin.ref),
    api(STORE,'GET','/contents/launch.json?ref='+pin.commit)]);
  requireTrue(ref.object?.sha===pin.commit&&digestBlob(file)===pin.digest,'private request pin changed');
  const v=JSON.parse(bodyOf(file));
  const resume=v.resume?.['rich-r0'];
  requireTrue(v.schema==='g700-rich-production-launch-v1'&&v.continuation==='rich-production-g2000-v1'&&
    v.planSha256===planDigest&&v.end===pin.generation&&resume?.generation===v.end-1&&positiveInt(resume.run)&&
    hex(resume.commit,40)&&hex(resume.workflow,40),'invalid native request lineage');
  return v;
}

export function proveWorkflowContext(run,jobs,sha,id,headRef){
  requireTrue(run.id===id&&run.head_sha===sha&&run.head_branch===BRANCH&&headRef===sha&&
    run.head_repository?.full_name===REPO&&run.path===FILE&&run.run_attempt===1&&
    ['push','workflow_dispatch'].includes(run.event)&&run.status==='in_progress','unverified sender identity');
  requireTrue(jobs.total_count===23&&jobs.jobs.length===23&&
    new Set(jobs.jobs.map(j=>j.name)).size===23&&JOBS.every(name=>jobs.jobs.some(j=>
      j.name===name&&j.run_attempt===1&&j.status==='completed'&&j.conclusion==='success'))&&
    jobs.jobs.some(j=>j.name==='native-next'&&j.run_attempt===1&&j.status==='in_progress'),
    'required training jobs did not finish successfully');
  requireTrue(jobs.jobs.find(j=>j.name==='learner').steps?.some(s=>s.name==='learner'&&s.conclusion==='success'),
    'learner validation missing');
}

export async function proveSeal(api,run,pin,request){
  const ref='lab/g700-rich/run-'+run.id+'/rich-r0/g'+pin.generation;
  const seal=(await getRef(api,STORE,ref)).object?.sha;
  requireTrue(hex(seal,40),'current seal missing');
  const earlier=request.resume['rich-r0'];
  const oldRef='lab/g700-rich/run-'+earlier.run+'/rich-r0/g'+earlier.generation;
  const [idx,tree,prev]=await Promise.all([readJson(api,STORE,'index.json',seal),
    api(STORE,'GET','/git/commits/'+seal),getRef(api,STORE,oldRef)]);
  requireTrue(prev.object?.sha===earlier.commit&&idx.generation===pin.generation,'previous seal or archive index mismatch');
  const [asset,root]=await Promise.all([
    api(STORE,'GET','/releases/assets/'+idx.release_asset.id),
    api(STORE,'GET','/git/trees/'+tree.tree.sha)]);
  requireTrue(asset.id===idx.release_asset.id&&asset.state==='uploaded'&&asset.size===idx.release_asset.size&&
    hex(idx.release_asset.sha256,64)&&asset.digest==='sha256:'+idx.release_asset.sha256,'archive not verified');
  const rowMeta=root.tree.find(x=>x.path==='report.json');
  requireTrue(rowMeta&&rowMeta.size<=8000000&&hex(rowMeta.sha,40),'report blob invalid');
  const q=JSON.parse(bodyOf(await api(STORE,'GET','/git/blobs/'+rowMeta.sha)));
  const a=q.generations?.at(-1),b=q.generations?.at(-2);
  requireTrue(q.schema==='g700-rich-production-report-v1'&&q.workflow===run.head_sha&&q.run===run.id&&
    q.arm==='rich'&&q.rep===0&&q.researchOnly===true&&q.championPromoted===false&&
    q.planSha256===request.planSha256&&q.endGeneration===pin.generation&&a?.generation===pin.generation&&
    b?.generation===a.generation-1&&b.generation===a.inputGeneration&&b.bootstrapSha256===a.priorBootstrapSha256&&
    b.newManifestSha256===a.oldManifestSha256&&b.newModelManifestSha256===a.oldModelManifestSha256&&
    a.bootstrapSha256===q.finalBootstrapSha256&&a.roles?.fixed?.matches===256&&
    a.roles?.historical?.matches===512&&a.roles?.self?.matches===512,'sealed validation or prior digest mismatch');
  return seal;
}

export async function commitOnly(api,parent,entries,message){
  const p=await api(STORE,'GET','/git/commits/'+parent);
  const t=await api(STORE,'POST','/git/trees',{base_tree:p.tree.sha,tree:entries.map(([path,content])=>({path,mode:'100644',type:'blob',content}))});
  const c=await api(STORE,'POST','/git/commits',{message,parents:[parent],tree:t.sha,
    author:{name:'League Handoff',email:'actions@users.noreply.github.com'}});
  requireTrue(hex(c.sha,40),'missing private commit');
  return c.sha;
}

async function createOnce(api,ref,computeCommit){
  try{await getRef(api,STORE,ref);return false;}catch(err){if(!noRef(err))throw err;}
  const c=await computeCommit();
  try{await api(STORE,'POST','/git/refs',{ref:'refs/heads/'+ref,sha:c});}
  catch(err){if(leaseConflict(err))return false;throw err;}
  requireTrue((await getRef(api,STORE,ref)).object?.sha===c,'private ref readback failed');
  return c;
}

export async function capacityState(api,runId,{pause=ms=>new Promise(resolve=>setTimeout(resolve,ms))}={}){
  const statuses=['queued','in_progress','waiting','requested','pending'];
  for(const delay of [0,400,900,1700,3200,5000,7500]){
    if(delay)await pause(delay);
    const groups=await Promise.all(statuses.map(status=>api(REPO,'GET','/actions/runs?status='+status+'&per_page=50')));
    // A positive competing run is sufficient to stop. An apparently empty but
    // inconsistent count is never consent to dispatch, even after all retries.
    if(groups.some(x=>Array.isArray(x?.workflow_runs)&&x.workflow_runs.some(r=>positiveInt(r?.id)&&r.id!==runId)))
      return 'CAPACITY_OCCUPIED';
    if(groups.every(x=>Array.isArray(x?.workflow_runs)&&Number.isSafeInteger(x.total_count)
      &&x.total_count===x.workflow_runs.length&&x.workflow_runs.every(r=>r?.id===runId)))return 'CAPACITY_CLEAR';
  }
  fail('incomplete capacity snapshot');
}

export async function sender({api,runId,head,pin,planDigest,canaryStop=STOP}){
  const [run,j,live,req]=await Promise.all([api(REPO,'GET','/actions/runs/'+runId),
    api(REPO,'GET','/actions/runs/'+runId+'/jobs?per_page=50'),getRef(api,REPO,BRANCH),
    loadRequest(api,pin,planDigest)]);
  proveWorkflowContext(run,j,head,runId,live.object?.sha);
  const seal=await proveSeal(api,run,pin,req),n=pin.generation;
  if(n===STOP)return 'FINAL_CHECKPOINT';
  if(n%100===0)return 'WAIT_FOR_MILESTONE';
  requireTrue(Number.isInteger(canaryStop)&&canaryStop>=1001&&canaryStop<=STOP,'invalid pilot cap');
  if(n>=canaryStop)return 'NATIVE_CANARY_COMPLETE';
  const generation=n+1;
  const ref='lab/g700-rich/launch-continuous-g'+generation+'-a1';
  if(await capacityState(api,runId)==='CAPACITY_OCCUPIED')return 'CAPACITY_OCCUPIED';
  const next=compact({...req,end:generation,resume:{'rich-r0':{run:runId,commit:seal,workflow:head,generation:n}}});
  const dispatch=compact({schema:'league-native-dispatch-v1',generation,parentRun:runId,parentHead:head,requestDigest:hash(next)});
  const nativeCommit=await createOnce(api,ref,()=>commitOnly(api,pin.commit,[['launch.json',next],
    ['native-dispatch.json',dispatch]],'Arm one native league handoff'));
  if(!nativeCommit)return 'RECONCILE_EXISTING_CLAIM';
  requireTrue((await getRef(api,REPO,BRANCH)).object?.sha===head,'isolated branch changed before dispatch');
  try{await api(REPO,'POST','/actions/workflows/g700-rich-parallel.yml/dispatches',{ref:BRANCH,
    inputs:{operation:'advance',parent_run:String(runId),request_pin:[ref,nativeCommit,hash(next)].join(' ')}});}
  catch{return 'RECONCILE_AMBIGUOUS_DISPATCH';}
  return 'NATIVE_DISPATCH_ACCEPTED';
}


export function proveClaimRunnerIdentity(env,checkoutHead,runId,head){
  // GitHub supplies these immutable context variables to the running job.
  // The receiver does not need an extra token permission to query its own run.
  requireTrue(env.GITHUB_ACTIONS==='true'&&env.RUNNER_ENVIRONMENT==='github-hosted'&&
    env.GITHUB_JOB==='prepare'&&env.GITHUB_REPOSITORY===REPO&&
    env.GITHUB_REF==='refs/heads/'+BRANCH&&env.GITHUB_WORKFLOW_REF===REPO+'/'+FILE+'@refs/heads/'+BRANCH&&
    env.GITHUB_SHA===head&&env.GITHUB_WORKFLOW_SHA===head&&checkoutHead===head&&
    env.GITHUB_EVENT_NAME==='workflow_dispatch'&&env.GITHUB_RUN_ATTEMPT==='1'&&
    env.GITHUB_RUN_ID===String(runId)&&positiveInt(runId)&&hex(head,40),
    'native execution origin mismatch');
}

export async function executionClaim({api,runId,head,pin,parentRun,planDigest,runner=null}){
  if(runner)proveClaimRunnerIdentity(runner.env,runner.checkoutHead,runId,head);
  const [run,req,receipt,live]=await Promise.all([runner?null:api(REPO,'GET','/actions/runs/'+runId),
    loadRequest(api,pin,planDigest),readJson(api,STORE,'native-dispatch.json',pin.commit),getRef(api,REPO,BRANCH)]);
  const origin=runner||(
    run?.id===runId&&run.run_attempt===1&&run.head_sha===head&&
    run.head_branch===BRANCH&&run.head_repository?.full_name===REPO&&run.event==='workflow_dispatch'&&
    run.path===FILE&&run.status==='in_progress');
  requireTrue(origin&&live.object?.sha===head&&positiveInt(parentRun)&&runId!==parentRun,
    'native execution origin mismatch');
  requireTrue(pin.attempt===1&&receipt.schema==='league-native-dispatch-v1'&&receipt.generation===pin.generation&&
    receipt.parentRun===parentRun&&req.resume['rich-r0'].run===parentRun&&
    req.resume['rich-r0'].workflow===receipt.parentHead&&receipt.parentHead===head&&
    receipt.requestDigest===pin.digest,'native execution was not authorized');
  const ref='lab/g700-rich/native-execution-g'+pin.generation;
  const exec=compact({schema:'league-native-execution-v1',target:pin.generation,run:runId,head,request:pin.commit});
  requireTrue(await createOnce(api,ref,()=>commitOnly(api,pin.commit,[['native-execution.json',exec]],
    'Claim one native training run before allocating actors')),'duplicate generation, reconcile before continuing');
  return 'NATIVE_EXECUTION_CLAIMED';
}

export async function cli(env,command){
  requireTrue(env.GITHUB_REPOSITORY===REPO&&env.GITHUB_REF==='refs/heads/'+BRANCH&&
    env.GITHUB_RUN_ATTEMPT==='1'&&hex(env.GITHUB_SHA,40)&&/^\d+$/.test(env.GITHUB_RUN_ID),'outside isolated native branch');
  const runId=Number(env.GITHUB_RUN_ID),head=env.GITHUB_SHA;
  const lines=(await readFile(LAUNCH,'utf8')).trimEnd().split('\n');
  const planDigest=lines[0]?.split(' ')[2];
  requireTrue(lines.length===4&&hex(planDigest,64),'pinned plan unavailable');
  const pin=parsePin(env.GITHUB_EVENT_NAME==='workflow_dispatch'?env.LEAGUE_REQUEST_PIN:lines[1]);
  const api=makeApi(env,globalThis.fetch,command==='sender',command==='claim');
  if(command==='claim'){
    const checkoutHead=execFileSync('git',['rev-parse','HEAD'],{encoding:'utf8'}).trim();
    const runner={env,checkoutHead};
    return executionClaim({api,runId,head,pin,planDigest,parentRun:Number(env.LEAGUE_PARENT_RUN),runner});
  }
  if(command==='sender')return sender({api,runId,head,pin,planDigest,canaryStop:env.LEAGUE_NATIVE_CANARY_STOP?Number(env.LEAGUE_NATIVE_CANARY_STOP):STOP});
  fail('unsupported native controller command');
}
if(process.argv[1]&&import.meta.url.endsWith('/'+process.argv[1].split('/').at(-1))){
  try{console.log(await cli(process.env,process.argv[2]));}
  catch(error){const m=error?.message;const api=/^(?:public|handoff) (?:GET|POST) (?:actions|git|contents|releases|other) HTTP [1-5][0-9]{2}$/.test(m);const known=new Set(['unexpected GitHub API origin','repository outside handoff scope','unexpected API path','handoff token unavailable','private request pin changed','invalid native request lineage','unverified sender identity','required training jobs did not finish successfully','learner validation missing','current seal missing','previous seal or archive index mismatch','archive not verified','report blob invalid','sealed validation or prior digest mismatch','invalid pilot cap','incomplete capacity snapshot','missing private commit','private ref readback failed','isolated branch changed before dispatch','native execution origin mismatch','native execution was not authorized','duplicate generation, reconcile before continuing','outside isolated native branch','pinned plan unavailable','invalid launch pointer','unsupported native controller command']);console.error('League native handoff failed closed: '+(api||known.has(m)?m:'transport or decoding error'));process.exitCode=1;}
}
