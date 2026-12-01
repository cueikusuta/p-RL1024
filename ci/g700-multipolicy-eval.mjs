import assert from 'node:assert/strict';
import {readFileSync,writeFileSync,renameSync} from 'node:fs';
import {resolve,join} from 'node:path';
import {pathToFileURL} from 'node:url';
import {createHash} from 'node:crypto';
const [eng,first,count,out,gaArg,gbArg,aDir,bDir]=process.argv.slice(2);
const fixed=new Map([['AQ','aq-base'],['V2E','strategy-v2-e'],['Basic','basic']]);
const ga=Number(gaArg), gb=fixed.has(gbArg)?null:Number(gbArg);
const sha=p=>createHash('sha256').update(readFileSync(p)).digest('hex');
const manifest=(dir,g)=>{
  const m=JSON.parse(readFileSync(join(dir,'manifest.json')));
  assert.equal(m.generation,g);
  assert.equal(m.engine_sha,'ea81165993110ee9fb3a09dcb97c6708c0d7397b');
  assert.equal(m.source_sha,'52db2cf0367579ee7f9b097a404649cdad47e903');
  assert.equal(m.schema,'rnad-integrated-policy-actor-bundle-v1');
  assert.deepEqual(Object.keys(m.files).sort(),['battle','draft','selection','values']);
  for(const [name,pin] of Object.entries(m.files))assert.equal(sha(join(dir,name+'.json')),pin);
  return sha(join(dir,'manifest.json'));
};
assert(Number.isSafeInteger(ga)&&ga>0&&(gb===null||Number.isSafeInteger(gb)&&gb>0&&gb!==ga));
assert(Number.isSafeInteger(+first)&&+first>0&&Number.isSafeInteger(+count)&&+count>0&&+count<=512);
const a=resolve(aDir),b=gb===null?null:resolve(bDir), pins=[manifest(a,ga),b?manifest(b,gb):null];
const engine=resolve(eng);process.chdir(engine);
const at=p=>pathToFileURL(join(engine,p));
const {createIntegratedAQSession}=await import(at('scripts/rnad/evaluate-shared-g012-vs-aq.mjs'));
const {runStrategyMatch}=await import(at('aq-runtime/scripts/dev/simulator/strategy-match.js'));
const {createOpponent}=await import(at('models/aq-base.mjs'));
const aq=gbArg==='AQ'?createOpponent():null;
const AQ='5ccc11a3362c7f5a8874847e3afc1f19c539d4ef258bd82704f53d8a1db1946e';
if(aq)assert.equal(aq.modelSha256,AQ);
const rows=[];
for(let seed=+first;seed<+first+(+count);seed++)for(const seat of [0,1]){
 const sessions=[];
 sessions[seat]=createIntegratedAQSession({modelDir:a,seat});
 sessions[1-seat]=b?createIntegratedAQSession({modelDir:b,seat:1-seat}):null;
 const policies=sessions.map(x=>x?'pure-rl-linear':fixed.get(gbArg));
 const r=runStrategyMatch({seed,policies,pureRlAllPhases:true,pureRlSessions:sessions,strategyMode:'integrated',
  ...((aq||gbArg==='V2E')?{v2Weights:{blend:.28,exposure:.75,continuation:.4}}:{}),
  ...(aq?{aqBase:aq}:{})});
 assert(r.completed&&[0,1].includes(r.winner)&&r.score[r.winner]===4&&r.score[1-r.winner]<4&&r.roundWinners.length===r.rounds);
 for(const [s,session] of sessions.entries())if(session){
   const st=r.pureRlStats?.[s];
   assert(st?.updates===0&&st.pending===false&&st.accepted_decisions===r.actionCounts[s]+2*r.rounds);
 }
 rows.push([seed,seat,Number(r.roundWinners[0]===seat),Number(r.winner===seat),r.roundWinners.map(x=>Number(x===seat)).join('')]);
}
writeFileSync(out+'.tmp',JSON.stringify({a:ga,b:gb??gbArg,pins,aq:aq?AQ:null,rows})+'\n',{flag:'wx'});
renameSync(out+'.tmp',out);
