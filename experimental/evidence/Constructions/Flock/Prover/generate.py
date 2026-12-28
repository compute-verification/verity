"""Writes `WP/`: the honest prover's definitions, copied from the proofs without their Mathlib imports so that they
compile natively, with the changes `Whole.lean` lists. Each change must match its source exactly once.

    python generate.py REPOSITORY OUT"""
import re,os,sys
R=os.path.join(sys.argv[1],'security/Proofs/Flock/Claims/Complete/')
os.chdir(sys.argv[2])
os.makedirs('WP',exist_ok=True)
M={'Prover/Transcript':'Transcript','Prover/Piop':'Piop','Prover/Ligerito':'Ligerito','Zk/Piop':'ZkPiop','Zk/Tape':'ZkTape','Zk/Ligerito':'ZkLigerito','Zk/Inner':'ZkInner'}
names={('Proofs.Flock.Claims.Complete.'+k.replace('/','.')):'WP.'+v for k,v in M.items()}
def sub(s,a,b):
    assert s.count(a)==1,(a,s.count(a)); return s.replace(a,b)
def clean(s):
    out=[]
    for l in s.splitlines():
        if re.match(r'(public )?import Mathlib',l): continue
        m=re.match(r'((?:public )?import )(\S+)$',l)
        if m:
            t=m[2]
            if t in names: l=m[1]+names[t]
            elif t.startswith('Proofs'): l='-- '+l
        out.append(l)
    return '\n'.join(out)+'\n'
for k,v in M.items():
    s=clean(open(R+k+'.lean').read())
    if v=='Ligerito':
        s=sub(s,'let rows := encodeRows lv g','let rows := Flock.ZkServer.Finish.rowsOf lv g')
        s=sub(s,'public import Flock.Ligerito\n','public import Flock.Ligerito\npublic import Flock.ZkServer.Finish\n')
    if v=='ZkLigerito':
        s=sub(s,'(encodeRowsZk lv tPad g extra lanePad) salt','(Flock.ZkServer.Link.rows lv tPad g extra lanePad) salt')
    open('WP/'+v+'.lean','w').write(s)
s=open(R+'Zk/Session.lean').read()
b=s[s.index('/-- The shape `Zk.verifyRepWith`'):]
b=sub(b,'(words : List Nat) : TMW M Unit := do','(words : Flock.ZkServer.Frame.MaskSlot) : TMW M Unit := do')
b=sub(b,'if MaskRank.maskRankOk (prior ++ MaskRank.roundPoints m kLog t.rounds) words then pure ()',
 'let pts := prior ++ MaskRank.roundPoints m kLog t.rounds\n  if Flock.ZkServer.Frame.maskRank (pts.map List.toArray) words kLog = 128 * pts.size then pure ()')
b=sub(b,'(prior : Array (List F128)) (words : List Nat) : TMW M Zk.ZkProof','(prior : Array (List F128)) (words : Flock.ZkServer.Frame.MaskSlot) : TMW M Zk.ZkProof')
b=sub(b,'(words : Array (List Nat))','(words : Array Flock.ZkServer.Frame.MaskSlot)')
b=sub(b,'FlockSoundness.Discharge.ZkView.encZk (shapeZk','Flock.ZkServer.Finish.encZk (Flock.ZkServer.Finish.shapeZk')
b=sub(b,'let record ← recordJson hs spec rootB points streams proofs','let record := ""')
mr=open(R+'Zk/MaskRank.lean').read()
i=mr.index('def claimPoints'); j=mr.index('theorem claimPoints_size')
open('WP/ZkSession.lean','w').write('module\n\npublic import WP.ZkPiop\npublic import WP.ZkInner\npublic import WP.ZkLigerito\n\n@[expose] public section\n\nnamespace FlockComplete.MaskRank\nopen Flock\n'+mr[i:j].replace('ℕ','Nat')+'\nend FlockComplete.MaskRank\n\nnamespace FlockComplete\nopen Flock Transcript\n'+b)
s=open(R+'Prover/Session.lean').read()
i=s.index('/-- The shape `verifyRepWith`'); j=s.index('/-- Lowercase hex'); k=s.index('/-- **The honest session** on')
b=s[i:j]+s[k:]
b=sub(b,'let record ← recordJson hs spec rootB points streams proofs','let record := ""')
b=sub(b,'FlockVBridge.Family.encodeProof','Flock.Wire.proofFile')
open('WP/Session.lean','w').write('module\n\npublic import WP.Ligerito\n\n@[expose] public section\n\nnamespace FlockComplete\nopen Flock Transcript\n'+b)
