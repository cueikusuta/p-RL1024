import {readFileSync} from 'node:fs';
import {join} from 'node:path';
import {runAASmoke} from './preflight.mjs';
try {
 const [scratch,fixedPins,evaluator,engine]=process.argv.slice(2);
 const q=JSON.parse(readFileSync(fixedPins,'utf8'));
 const pins=Object.fromEntries(q.expected.map(x=>[x.generation,{g:x.generation,engine:'ea81165993110ee9fb3a09dcb97c6708c0d7397b',source:'52db2cf0367579ee7f9b097a404649cdad47e903',manifest:x.manifest,files:x.files,dir:join(scratch,'work','bootstrap-g'+x.generation,'actor')}]));
 // Diagnostic only. Not in the official frozen evaluation or held-out set.
 runAASmoke({temp:scratch,engine,evaluator,evaluatorSHA:q.evaluator,first:918590003,count:2,timeout:90000,pins});
} catch { process.exitCode=1; }
