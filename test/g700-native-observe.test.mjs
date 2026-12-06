import test from 'node:test';
import assert from 'node:assert/strict';
import {resolveNativeGeneration} from '../ci/g700-native-observe.mjs';
const h='a'.repeat(40), same='b'.repeat(40);
const m=(target,run)=>({target,run,head:h,request:same});
const r=(id,conclusion='success')=>({id,head_sha:h,head_branch:'perf/league-private-handoff-synthetic-20261127',head_repository:{full_name:'cueikusuta/p-RL1024'},path:'.github/workflows/g700-rich-parallel.yml',event:'workflow_dispatch',run_attempt:1,status:'completed',conclusion});
const s=(generation,run)=>[generation,{run,workflow:h,generation,archiveVerified:true}];
test('native multi-generation same-head workflow lineage uses claim/run/verified seal',()=>assert.deepEqual(
 resolveNativeGeneration({anchor:1370,head:h,marks:[m(1372,3),m(1371,2)],runs:[r(2),r(3)],seals:new Map([s(1371,2),s(1372,3)])}),
 {status:'sealed',generation:1372,run:3}));
test('milestone and G2000 remain gated with verified archive',()=>{
 for(const [anchor,status] of [[1399,'evaluate'],[1999,'finished']])assert.equal(
 resolveNativeGeneration({anchor,head:h,marks:[m(anchor+1,2)],runs:[r(2)],seals:new Map([s(anchor+1,2)])}).status,status);
});
test('native run success without seal, gap and competing duplicate receipts reject',()=>{
 const a={anchor:1370,head:h,runs:[r(2)],seals:new Map()};
 assert.throws(()=>resolveNativeGeneration({...a,marks:[m(1371,2)]}),/exact verified seal/);
 assert.throws(()=>resolveNativeGeneration({...a,marks:[m(1372,2)]}),/gap/);
 assert.throws(()=>resolveNativeGeneration({...a,marks:[m(1371,2),m(1371,2)]}),/ambiguous/);
});
test('waiting, failed, or uncanonical claims never make it to evaluation',()=>{
 const a={anchor:1370,head:h,marks:[m(1371,2)],seals:new Map()};
 assert.equal(resolveNativeGeneration({...a,runs:[{...r(2),status:'queued'}]}).status,'active');
 assert.equal(resolveNativeGeneration({...a,runs:[r(2,'failure')]}).status,'failed');
 assert.throws(()=>resolveNativeGeneration({...a,runs:[{...r(2),event:'pull_request'}]}),/canonical/);
});
