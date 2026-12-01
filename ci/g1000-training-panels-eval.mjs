import assert from 'node:assert/strict';
import {readFileSync,writeFileSync,renameSync} from 'node:fs';
import {resolve,join} from 'node:path';
import {pathToFileURL} from 'node:url';
import {createHash} from 'node:crypto';
const [eng,rootArg,candidateArg,panel,firstArg,countArg,outArg]=process.argv.slice(2);
const candidate=Number(candidateArg),first=Number(firstArg),count=Number(countArg);
const fixedIds=['aqbase001','coretrioaq001','base256','c005'];
const panels=['early','late',...fixedIds];
assert([700,1000].includes(candidate)&&panels.includes(panel)&&Number.isSafeInteger(first)&&first>0&&Number.isSafeInteger(count)&&count>0&&count<=512);
const root=resolve(rootArg),engine=resolve(eng),out=resolve(outArg);
const reads=p=>JSON.parse(readFileSync(p));
const sha=p=>createHash('sha256').update(readFileSync(p)).digest('hex');
const model=g=>join(root,'bootstrap-g'+g);
const archives={};
for(const g of [700,1000]){
 const d=model(g),m=reads(join(d,'generation-manifest.json'));
 assert.equal(m.generation,g);
 assert.equal(m.main_sha256,sha(join(d,'actor/manifest.json')));
 assert.deepEqual(m.opponents.historical.map(x=>x.id),[g-3,g-2,g-1].map(n=>'past-g'+n));
 assert.deepEqual(m.opponents.fixed.map(x=>x.id).sort(),fixedIds.map(x=>'fixed-'+x).sort());
 for(const x of m.opponents.historical)assert.equal(x.sha256,sha(join(d,'past',x.id,'manifest.json')));
 for(const x of m.opponents.fixed)assert.equal(x.sha256,sha(join(d,'fixed',x.id.slice(6)+(x.id.endsWith('001')?'-v1.json':'-v3.json'))));
 archives[g]=m;
}
assert.deepEqual(archives[700].opponents.fixed,archives[1000].opponents.fixed);
const aDir=join(model(candidate),'actor');
const historical=panel==='early'||panel==='late';
const opponentGen=panel==='early'?700:1000;
const opps=historical?archives[opponentGen].opponents.historical:archives[1000].opponents.fixed.filter(x=>x.id==='fixed-'+panel);
const ea='ea81165993110ee9fb3a09dcb97c6708c0d7397b',source='52db2cf0367579ee7f9b097a404649cdad47e903',schema='rnad-three-phase-features-v6';
process.chdir(engine);
const at=p=>pathToFileURL(join(engine,p));
const {session,approvedFixedSession}=await import(at('scripts/rnad/shared_league_actor.mjs'));
const {runRnadAcceptanceSmoke}=await import(at('scripts/dev/simulator/rnad-match.js'));
const mkOpp=o=>{
 if(historical){
   const dir=join(model(opponentGen),'past',o.id);
   return session({modelDir:dir,magnetDir:dir,epsilon:.02,trajectoryBattleSchema:schema});
 }
 const file=join(model(1000),'fixed',panel+(panel.endsWith('001')?'-v1.json':'-v3.json'));
 return panel.endsWith('001')?approvedFixedSession(reads(file),.02,schema):
    session({legacyPath:file,legacySha:o.sha256,epsilon:.02,trajectoryBattleSchema:schema});
};
const rows=[];
const modes=['greedy','epsilon','epsilon-priority'];
for(let seed=first;seed<first+count;seed++)for(const seat of [0,1]){
 const idx=historical?(seed-915400001)%3:0,opp=opps[idx];
 const res=[];
 for(const mode of modes){
  const ss=[null,null];
  ss[seat]=session({modelDir:aDir,magnetDir:aDir,epsilon:.02,
    greedy:mode==='greedy',priorityBehavior:mode==='epsilon-priority',trajectoryBattleSchema:schema,
    recordCandidates:mode==='epsilon-priority'});
  ss[1-seat]=mkOpp(opp);
  const r=runRnadAcceptanceSmoke({seed,matchId:'frozen-panels-'+candidate+'-'+panel+'-'+seed+'-'+seat,
    experimentId:'frozen-league-distribution-v1',sourceSha:source,engineSnapshotSha:ea,
    phasePolicies:ss.map(x=>x.func),policyVersions:[seat===0?'learner':opp.id,seat===1?'learner':opp.id],
    includeAcceptedHistory:true,ownPpSeats:[seat]});
  assert(r.completed&&[0,1].includes(r.winner)&&r.score[r.winner]===4&&r.score[1-r.winner]<4&&r.roundWinners.length===r.rounds);
  assert(ss.every((s,k)=>!s.pending&&s.saved.length===r.actionCounts[k]+2*r.rounds));
  const tilt=ss[seat].saved.filter(e=>e.priorityDistribution);
  const used=tilt.filter(e=>e.index===e.priorityAudit?.priorityIndex).length;
  assert(tilt.length<2&&(mode==='epsilon-priority'||tilt.length===0));
  res.push([r.roundWinners.map(x=>Number(x===seat)).join(''),tilt.length,used]);
 }
 rows.push([seed,seat,idx,...res]);
}
writeFileSync(out+'.tmp',JSON.stringify({candidate,panel,modes,learner:archives[candidate].main_sha256,opps,rows})+'\n',{flag:'wx'});
renameSync(out+'.tmp',out);
