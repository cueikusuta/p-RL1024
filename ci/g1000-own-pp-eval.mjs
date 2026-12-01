import assert from 'node:assert/strict';
import {readFileSync,writeFileSync,renameSync} from 'node:fs';
import {resolve,join} from 'node:path';
import {pathToFileURL} from 'node:url';
import {createHash} from 'node:crypto';

const [eng,firstArg,countArg,out,genArg,actorDir]=process.argv.slice(2);
const gen=Number(genArg), first=Number(firstArg), count=Number(countArg);
assert([600,700,800,1000].includes(gen));
assert(Number.isSafeInteger(first)&&first>0&&Number.isSafeInteger(count)&&count>0&&count<=512);
const actor=resolve(actorDir);
const sha=p=>createHash('sha256').update(readFileSync(p)).digest('hex');
const manifestPath=join(actor,'manifest.json');
const pin=sha(manifestPath);
const m=JSON.parse(readFileSync(manifestPath));
assert.equal(m.generation,gen);
assert.equal(m.engine_sha,'ea81165993110ee9fb3a09dcb97c6708c0d7397b');
assert.equal(m.source_sha,'52db2cf0367579ee7f9b097a404649cdad47e903');
assert.equal(m.schema,'rnad-integrated-policy-actor-bundle-v1');
assert.deepEqual(Object.keys(m.files).sort(),['battle','draft','selection','values']);
for(const [name,digest] of Object.entries(m.files)) assert.equal(sha(join(actor,name+'.json')),digest);
const engine=resolve(eng);
process.chdir(engine);
const at=p=>pathToFileURL(join(engine,p));
const {createIntegratedAQSession}=await import(at('scripts/rnad/evaluate-shared-g012-vs-aq.mjs'));
const {runStrategyMatch}=await import(at('aq-runtime/scripts/dev/simulator/strategy-match.js'));
const {createOpponent}=await import(at('models/aq-base.mjs'));
const {projectRnadObservation,rnadLegalActions}=await import(at('src/ml/legal-action-adapter.js'));
const {attachRnadOwnMovePpForPilot,projectRnadOwnPpObservation}=await import(at('src/ml/rnad-phase-features-v6-own-pp.js'));
const AQ='5ccc11a3362c7f5a8874847e3afc1f19c539d4ef258bd82704f53d8a1db1946e';
const aq=createOpponent();
assert.equal(aq.modelSha256,AQ);
const rows=[];
let tagged=0,spent=0,scopeChecks=0;
for(let seed=first;seed<first+count;seed++)for(const seat of [0,1]){
  const outcomes=[];
  for(const ownPP of [false,true]){
    let calls=0,hasSpent=false;
    const sessions=[null,null],policies=['aq-base','aq-base'];
    policies[seat]='pure-rl-linear';
    sessions[seat]=createIntegratedAQSession({modelDir:actor,seat,
      ...(ownPP?{projectBattleObservation:projectRnadOwnPpObservation}:{})});
    const r=runStrategyMatch({seed,policies,pureRlAllPhases:true,pureRlSessions:sessions,
      strategyMode:'integrated',v2Weights:{blend:.28,exposure:.75,continuation:.4},aqBase:aq,
      ...(ownPP?{pureRlBattleView(battle,s,view){
        assert.equal(s,seat);
        const v=attachRnadOwnMovePpForPilot(battle,s,view);
        if(!calls){
          const compact=projectRnadObservation(view,{seat});
          const pp=projectRnadOwnPpObservation(v,{seat});
          for(const member of pp.self.team)for(const move of member.moves){
            assert(Number.isSafeInteger(move.pp)&&Number.isSafeInteger(move.maxPP));
            delete move.pp; delete move.maxPP;
          }
          assert.deepEqual(pp,compact);
          assert.deepEqual(rnadLegalActions(v),rnadLegalActions(view));
          scopeChecks++;
        }
        calls++;
        if(v.rnadOwnMovePpPilot.team.some(m=>m.some(x=>x.pp<x.maxPP)))hasSpent=true;
        return v;
      }}:{})});
    assert(r.completed&&[0,1].includes(r.winner)&&r.score[r.winner]===4&&r.score[1-r.winner]<4&&r.roundWinners.length===r.rounds);
    const st=r.pureRlStats?.[seat];
    assert(st?.updates===0&&st.pending===false&&st.accepted_decisions===r.actionCounts[seat]+2*r.rounds);
    if(ownPP){assert.equal(calls,r.actionCounts[seat]); tagged+=calls; spent+=Number(hasSpent);}
    outcomes.push(r.roundWinners.map(x=>Number(x===seat)).join(''));
  }
  rows.push([seed,seat,...outcomes]);
}
assert(scopeChecks===2*count&&tagged>=scopeChecks);
const dest=resolve(out);
writeFileSync(dest+'.tmp',JSON.stringify({gen,pin,aq:AQ,tagged,spent,scopeChecks,rows})+'\n',{flag:'wx'});
renameSync(dest+'.tmp',dest);
