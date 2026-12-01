import assert from 'node:assert/strict';
import {readFileSync,writeFileSync,renameSync} from 'node:fs';
import {resolve,join} from 'node:path';
import {pathToFileURL} from 'node:url';
import {createHash} from 'node:crypto';

const [eng,startArg,countArg,out,mask,actorArg]=process.argv.slice(2);
const start=Number(startArg),count=Number(countArg);
assert(/^[01]{3}$/.test(mask)&&Number.isSafeInteger(start)&&start>0&&Number.isSafeInteger(count)&&count>0&&count<=512);
const actor=resolve(actorArg),engine=resolve(eng);
const sha=p=>createHash('sha256').update(readFileSync(p)).digest('hex');
const manifestPath=join(actor,'manifest.json');
const pin=sha(manifestPath),m=JSON.parse(readFileSync(manifestPath));
assert.equal(m.generation,mask==='111'?1000:700);
assert.equal(m.engine_sha,'ea81165993110ee9fb3a09dcb97c6708c0d7397b');
assert.equal(m.source_sha,'52db2cf0367579ee7f9b097a404649cdad47e903');
assert.equal(m.schema,'rnad-integrated-policy-actor-bundle-v1');
for(const [name,digest] of Object.entries(m.files)) assert.equal(sha(join(actor,name+'.json')),digest);
process.chdir(engine);
const at=p=>pathToFileURL(join(engine,p));
const {createIntegratedAQSession}=await import(at('scripts/rnad/evaluate-shared-g012-vs-aq.mjs'));
const {runStrategyMatch}=await import(at('aq-runtime/scripts/dev/simulator/strategy-match.js'));
const {createOpponent}=await import(at('models/aq-base.mjs'));
const {attachRnadOwnMovePpForPilot,projectRnadOwnPpObservation}=await import(at('src/ml/rnad-phase-features-v6-own-pp.js'));
const data=JSON.parse(readFileSync(join(engine,'data/catalog/battle-data.json')));
const aq=createOpponent(),aqPin='5ccc11a3362c7f5a8874847e3afc1f19c539d4ef258bd82704f53d8a1db1946e';
assert.equal(aq.modelSha256,aqPin);
const rows=[];
for(let seed=start;seed<start+count;seed++)for(const seat of [0,1]){
  const sessions=[null,null],policies=['aq-base','aq-base'];
  policies[seat]='pure-rl-linear';
  const s=createIntegratedAQSession({modelDir:actor,seat,projectBattleObservation:projectRnadOwnPpObservation});
  // Aggregate only. Count opportunities and uses, not actions or rosters.
  let priorityOffered=0,priorityUsed=0,voluntary=0,forced=0,battleChoices=0;
  sessions[seat]={...s,select(view){
    const choice=s.select(view);
    if(view.rnadOwnMovePpPilot){
      battleChoices++;
      const active=view.self.team[view.self.active];
      if(view.requestType==='turn'){
        const options=active.moves.flatMap((slot,i)=>!slot.disabled&&(data.moves[slot.id]?.priority??0)>0?[i]:[]);
        if(options.length)priorityOffered++;
        if(choice.kind==='move'&&options.includes(choice.index))priorityUsed++;
        if(choice.kind==='switch')voluntary++;
      }else if(choice.kind==='switch')forced++;
    }
    return choice;
  }};
  const r=runStrategyMatch({seed,policies,pureRlAllPhases:true,pureRlSessions:sessions,
    strategyMode:'integrated',v2Weights:{blend:.28,exposure:.75,continuation:.4},aqBase:aq,
    pureRlBattleView(battle,s,view){assert.equal(s,seat);return attachRnadOwnMovePpForPilot(battle,s,view);}});
  assert(r.completed&&[0,1].includes(r.winner)&&r.score[r.winner]===4&&r.score[1-r.winner]<4&&r.roundWinners.length===r.rounds);
  const st=r.pureRlStats?.[seat];
  assert(st?.updates===0&&st.pending===false&&st.accepted_decisions===r.actionCounts[seat]+2*r.rounds);
  assert.equal(battleChoices,r.actionCounts[seat]);
  rows.push([seed,seat,r.roundWinners.map(x=>Number(x===seat)).join(''),battleChoices,priorityOffered,priorityUsed,voluntary,forced]);
}
const dest=resolve(out);
writeFileSync(dest+'.tmp',JSON.stringify({mask,pin,files:m.files,aq:aqPin,rows})+'\n',{flag:'wx'});
renameSync(dest+'.tmp',dest);
