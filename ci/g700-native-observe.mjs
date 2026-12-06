const LEAGUE='cueikusuta/p-RL1024';
const WF='.github/workflows/g700-rich-parallel.yml';
const BR='perf/league-private-handoff-synthetic-20261127';
const YES=/^[a-f0-9]{40}$/;
const requireValue=(condition,text)=>{if(!condition)throw Error(text);};

/* Only scheduling logic; reads happen via a separately authenticated adapter. */
export function resolveNativeGeneration({anchor, head, marks, runs, seals}) {
  requireValue(YES.test(head)&&Number.isInteger(anchor)&&anchor>=1000&&anchor<=2000,'invalid native anchor');
  const byGeneration = new Map(), byRun = new Map();
  for (const run of runs) {
    requireValue(!byRun.has(run.id),'duplicate workflow metadata');
    byRun.set(run.id,run);
  }
  let g=anchor, latest = null;
  for(const m of marks){
    requireValue(Number.isInteger(m.target)&&m.target>anchor&&m.target<=2000&&YES.test(m.head)&&
      YES.test(m.request)&&Number.isSafeInteger(m.run)&&m.run>0,'invalid native execution receipt');
    requireValue(m.head===head&&!byGeneration.has(m.target)&&!Array.from(byGeneration.values()).some(x=>x.run===m.run),'ambiguous native execution receipt');
    byGeneration.set(m.target,m);
  }
  for(const m of [...byGeneration.values()].sort((a,b)=>a.target-b.target)){
    requireValue(m.target===g+1,'generation gap');
    const run=byRun.get(m.run);
    requireValue(run?.path===WF&&run.head_repository?.full_name===LEAGUE&&run.head_branch===BR&&run.head_sha===head&&
      run.run_attempt===1&&run.event==='workflow_dispatch','native execution does not bind to a canonical run');
    if(latest)requireValue(latest.status==='sealed','a generation started before its predecessor sealed');
    const s=seals.get(m.target);
    if(run.status==='completed'&&run.conclusion==='success'){
      requireValue(s?.run===m.run&&s.workflow===head&&s.generation===m.target&&s.archiveVerified===true,
        'successful run does not have the exact verified seal');
      latest={generation:m.target,run:m.run,status:'sealed'};
    }else if(run.status==='completed'){
      latest={generation:m.target,run:m.run,status:'failed',conclusion:run.conclusion};
    }else{
      latest={generation:m.target,run:m.run,status:'active'};
    }
    g=m.target;
  }
  if(!latest)return {generation:anchor,status:'no native child observed'};
  if(latest.status==='sealed'&&latest.generation===2000)return {...latest,status:'finished'};
  if(latest.status==='sealed'&&latest.generation%100===0)return {...latest,status:'evaluate'};
  return latest;
}
