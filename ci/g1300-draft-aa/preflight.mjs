import { strict as assert } from 'node:assert';
import { createHash } from 'node:crypto';
import { spawnSync } from 'node:child_process';
import { copyFileSync, constants, lstatSync, mkdirSync, mkdtempSync, readFileSync, realpathSync, rmSync } from 'node:fs';
import { basename, join, resolve } from 'node:path';

export const names = ['battle','draft','selection','values'];
const AQ = '5ccc11a3362c7f5a8874847e3afc1f19c539d4ef258bd82704f53d8a1db1946e';
export const hash = data => createHash('sha256').update(data).digest('hex');
const hex = (s,n) => typeof s==='string' && s.length===n && /^[a-f0-9]+$/.test(s);
function regular(p) {
  assert(lstatSync(p).isFile() && realpathSync(p) === resolve(p));
  return readFileSync(p);
}
export function verify(dir,pin,gen) {
  assert([1200,1300].includes(gen) && pin.g===gen && hex(pin.manifest,64) && hex(pin.engine,40) && hex(pin.source,40));
  const payload = regular(join(dir,'manifest.json')); assert.equal(hash(payload),pin.manifest);
  const m = JSON.parse(payload);
  assert(m.generation===gen && m.engine_sha===pin.engine && m.source_sha===pin.source && m.schema==='rnad-integrated-policy-actor-bundle-v1');
  assert.deepEqual(Object.keys(m.files).sort(),names);
  assert.deepEqual(Object.keys(pin.files).sort(),names);
  for (const k of names) {
    assert(hex(pin.files[k],64) && m.files[k]===pin.files[k]);
    const b = regular(join(dir,k+'.json')); assert.equal(hash(b),pin.files[k]);
    if(k==='draft') {
      const d=JSON.parse(b);
      assert(d.architecture==='deepsets-soft' && d.feature_width===499 && d.team_width===73);
    }
  }
}
export function checkRows(x,pin,first,count){
  assert(x.a===pin.g && x.b==='AQ' && x.aq===AQ);
  assert.deepEqual(x.pins,[pin.manifest,null]); assert.equal(x.rows.length,2*count);
  for(let i=0;i<x.rows.length;i++){
    const row=x.rows[i];assert(row.length===5);
    const [seed,seat,f,w,b]=row;
    assert(seed===first+Math.floor(i/2) && seat===i%2 && /^[01]{4,7}$/.test(b));
    assert.equal(f,+b[0]); const n=(b.match(/1/g)||[]).length,zeros=b.length-n;
    assert(n===4&&zeros<4&&b.at(-1)==='1'&&w===1 || zeros===4&&n<4&&b.at(-1)==='0'&&w===0);
  }
}
export function runAASmoke({temp,engine,evaluator,evaluatorSHA,pins,first,count,timeout=45000}) {
  assert(Number.isSafeInteger(first) && first>0 && Number.isSafeInteger(count) && count>0 && count<=4);
  assert.equal(hash(regular(evaluator)),evaluatorSHA);
  const work=mkdtempSync(join(resolve(temp),'aa-'));
  try {
    for(const g of [1200,1300]){
      const pin=pins[g],from=pin.dir;
      verify(from,pin,g);
      const copied=join(work,'identity-'+g); mkdirSync(copied,{mode:0o700});
      for(const k of ['manifest',...names]){
        const file=k+'.json';copyFileSync(join(from,file),join(copied,file),constants.COPYFILE_EXCL);
      }
      verify(copied,pin,g);
      const run=(dir,suffix)=>{
        const out=join(work,g+'-'+suffix+'.json');
        const r=spawnSync(process.execPath,[evaluator,engine,String(first),String(count),out,String(g),'AQ',dir],
                           {stdio:'ignore',timeout});
        assert(r.status===0 && !r.error);
        const x=JSON.parse(regular(out));
        checkRows(x,pin,first,count);
        return x;
      };
      assert.deepEqual(run(copied,'identity'),run(from,'original'));
    }
  } finally {
    assert(basename(work).startsWith('aa-'));
    rmSync(work,{recursive:true,force:true});
  }
}
