import assert from 'node:assert/strict';
import {readFileSync,writeFileSync,renameSync} from 'node:fs';
import {resolve,join} from 'node:path';
import {pathToFileURL} from 'node:url';
import {createHash} from 'node:crypto';

const [eng,startArg,countArg,out,mask,actorArg]=process.argv.slice(2);
const start=Number(startArg),count=Number(countArg);
assert(/^(700700|800700|1000700|800800)$/.test(mask)&&Number.isSafeInteger(start)&&start>0&&Number.isSafeInteger(count)&&count>0&&count<=512);
const actor=resolve(actorArg),engine=resolve(eng);
const sha=p=>createHash('sha256').update(readFileSync(p)).digest('hex');
const manifestPath=join(actor,'manifest.json');
const pin=sha(manifestPath),m=JSON.parse(readFileSync(manifestPath));
assert.equal(m.generation,mask==='800800'?800:700);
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
const {scoreStrategyDraftRoster}=await import(at('aq-runtime/src/ai/team-assessment.js'));
const {teamCost}=await import(at('aq-runtime/src/draft.js'));
const rows=[];
for(let seed=start;seed<start+count;seed++)for(const seat of [0,1]){
  const sessions=[null,null],policies=['aq-base','aq-base'];
  policies[seat]='pure-rl-linear';
  const s=createIntegratedAQSession({modelDir:actor,seat,projectBattleObservation:projectRnadOwnPpObservation});
  let initial=null,selectedMega=null;
  sessions[seat]={...s,select(view){
    const choice=s.select(view);
    if(view.round===1 && view.phase==='draft'){
      assert(initial===null&&view.self.carry.length===0);
      const offer=view.self.fresh;
      const chosen=choice.map(id=>offer.find(x=>x.instanceId===id));
      assert(chosen.length===6&&chosen.every(Boolean));
      const offerPin=createHash('sha256').update(JSON.stringify(offer.map(e=>e.setId))).digest('hex').slice(0,16);
      const rosterPin=createHash('sha256').update(JSON.stringify(chosen.map(e=>e.setId).sort())).digest('hex').slice(0,16);
      initial=[offerPin,rosterPin,teamCost(chosen,[]),chosen.filter(x=>x.mega).length,
        Math.max(...chosen.map(x=>x.cost)),scoreStrategyDraftRoster(chosen,{data,credits:view.self.credits})];
    }else if(view.round===1 && view.phase==='selection'){
      assert(initial!==null&&selectedMega===null);
      selectedMega=choice.map(id=>view.self.team.find(x=>x.instanceId===id)).filter(x=>x?.mega).length;
    }
    return choice;
  }};
  const r=runStrategyMatch({seed,policies,pureRlAllPhases:true,pureRlSessions:sessions,
    strategyMode:'integrated',v2Weights:{blend:.28,exposure:.75,continuation:.4},aqBase:aq,
    pureRlBattleView(battle,s,view){assert.equal(s,seat);return attachRnadOwnMovePpForPilot(battle,s,view);}});
  assert(r.completed&&[0,1].includes(r.winner)&&r.score[r.winner]===4&&r.score[1-r.winner]<4&&r.roundWinners.length===r.rounds);
  const st=r.pureRlStats?.[seat];
  assert(st?.updates===0&&st.pending===false&&st.accepted_decisions===r.actionCounts[seat]+2*r.rounds);
  assert(initial!==null&&Number.isSafeInteger(selectedMega));
  rows.push([seed,seat,r.roundWinners.map(x=>Number(x===seat)).join(''),...initial,selectedMega]);
}
const dest=resolve(out);
writeFileSync(dest+'.tmp',JSON.stringify({mask,pin,files:m.files,aq:aqPin,rows})+'\n',{flag:'wx'});
renameSync(dest+'.tmp',dest);
