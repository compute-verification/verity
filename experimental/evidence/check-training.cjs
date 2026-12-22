const fs = require('node:fs'), vm=require('node:vm'), assert=require('node:assert/strict');
const {spawnSync}=require('node:child_process');
const html=fs.readFileSync('security/Proofs/Training/Training.html','utf8');
const els=Object.fromEntries([...html.matchAll(/id="([^"]+)"/g)].map(([_,id])=>[id,{}]));
els.knobs.checkValidity=()=>true;
const document={getElementById:id=>els[id],querySelectorAll:()=>[]};
const c={document};
vm.runInNewContext(html.split('<script>')[1].split('</script>')[0]+'\nthis.api={calculate,preset,presets,base,draw}',c);
const {calculate,presets,preset,base,draw}=c.api;
for(const [name,delta] of Object.entries({base:88,wide:72,bypass:0,loose:-120})){
 preset(name); const x=calculate(presets[name]); assert.equal(x.short,delta);assert.equal(x.excluded,delta>0);
 console.log(name,x.short,els.status.textContent)
}
preset("base");
els.credits.value=3201;draw();assert(els.ledger.hidden);
els.credits.value=0;els.ops.value=39;draw();assert.match(els.status.textContent,/Incompatible/);
const ps=[];
for(const d of [2,64,256,512]) for(const credits of [0,3040])for(const periods of [1,2]) for(const k of [4,8,16,256])
ps.push({...base,d,credits,periods,k});
const lines=ps.map(p=>'('+[p.d,p.ops,p.credits,p.r,p.k,p.n,p.s,p.periods,p.side,p.bypass].join(',')+')');
const source='import evidence.Proofs.Accounting.Receiver\nopen Verity.Matrix\ndef casesToCheck : List (Nat × Nat × Nat × Nat × Nat × Nat × Nat × Nat × Nat × Nat) := ['+lines.join(',')+']\n#eval casesToCheck.map fun (d,p,l,r,k,n,s,t,h,f) => let b := budget p l r k n s t h; (b, d + 40 - (b+f))\n';
const result=spawnSync('lean',['-j1','-DwarningAsError=true','--stdin'],{input:source,encoding:'utf8'});
assert.equal(result.status,0,result.stdout.slice(0,220));
const values=[...result.stdout.matchAll(/\((\d+),\s*(\d+)\)/g)];
assert.equal(values.length,ps.length);
for(const [i,p] of ps.entries()){
 const x=calculate(p);
 assert.equal(x.B,+values[i][1]);assert.equal(Math.max(x.short,0),+values[i][2]);
 const pop=2n**BigInt(64+2*p.d);
 const numerator=2n**BigInt(x.B+p.bypass+24+p.d);
 assert.equal(x.excluded,numerator+pop/100n < (90n*pop+99n)/100n);
}
console.log('Matched Lean budgets and nonnegative shortfalls, plus exact count checks for',ps.length,'cases. Invalid credit and inconsistent service controls passed.');
