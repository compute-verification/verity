import re,sys
R='/home/user/verity-exp/security/'
def edit(p,f):
    s=open(R+p).read(); t=f(s)
    assert t!=s, p
    open(R+p,'w').write(t)
# Table.lean
def table(s):
    s=s.replace("""(tr : Triple np) {N : ℕ}
    (dom : Fin N ↪ F) (nP q : ℕ) (pos : F → Fin N) (S : Statement)""","""(tr : Triple np)
    (code : Veil.PadCode F np) (S : Statement)""")
    s=s.replace("repZK dom np nP q pos tr ","Veil.veil code tr ")
    s=s.replace("tableAfterZK A P PA tr dom nP q pos S","tableAfterZK A P PA tr code S")
    s=s.replace("tablePadZK A P PA tr dom nP q pos S","tablePadZK A P PA tr code S")
    old_bind="""{N : ℕ} (dom : Fin N ↪ F) (nP q : ℕ) [NeZero (np + nP)]
    (pos : F → Fin N) (hpos : ∀ D : Finset (Fin N), prCoin (fun x => pos x ∈ D) ≤ (D.card : ℝ≥0∞) / N)
    (δ : ℝ≥0) (hL : np + nP ≤ N)
    (hδ : δ ≤ Code.relativeUniqueDecodingRadius (ReedSolomon.code dom (np + nP) : Set (Fin N → F)))"""
    assert s.count(old_bind)==2
    s=s.replace(old_bind,"(code : Veil.PadCode F np) [NeZero (np + code.nP)] (δ : ℝ≥0) (hcode : code.Valid δ)")
    s=s.replace("εInner N F q δ","code.error δ")
    # in tableAfterZK_sound body: tableAfterZK uses Cw; veil uses Cw
    a=s.index("theorem tableAfterZK_sound")
    body=s[a:].replace("Veil.veil code tr ","Veil.veil code tr ").replace("tableAfterZK A P PA tr code S","tableAfterZK A P PA tr code S")
    body=body.replace("tr ⟨N, dom, nP, q, pos⟩ δ ⟨hpos, hL, hδ⟩","tr code δ hcode")
    body=body.replace("""hlay P PA tr dom nP q
    pos hpos δ hL hδ C""","hlay P PA tr code δ hcode C")
    s=s[:a]+body
    return s
edit('Proofs/Flock/Soundness/Discharge/ZkSession/Table.lean',table)
# Session.lean
def session(s):
    s=s.replace("tableAfterZK A T.pads T.padsA T.tr T.dom T.nP T.q T.pos T.S","tableAfterZK A T.pads T.padsA T.tr T.code T.S")
    s=s.replace("""T.padsA
    T.tr T.dom T.nP T.q T.pos T.hpos T.δ T.hL T.hδ C""","""T.padsA
    T.tr T.code T.δ T.valid C""")
    s=s.replace("εInner T.N F T.q T.δ","T.code.error T.δ")
    return s
edit('Proofs/Flock/Soundness/Discharge/ZkSession/Session.lean',session)
# SessionDefs
edit('Proofs/Flock/Soundness/Discharge/ZkCoins/SessionDefs.lean',lambda s:s.replace("repZK T.dom T.np T.nP T.q T.pos T.tr","Veil.veil T.code T.tr"))
# OracleP
def oraclep(s):
    s=s.replace("""def repZP {N : ℕ} (dom : Fin N ↪ F) (s nP q : ℕ) (pos : F → Fin N) {nA : ℕ} (tr : Triple s)""","""def repZP {s : ℕ} (code : Veil.PadCode F s) {nA : ℕ} (tr : Triple s)""")
    s=s.replace("let b ← innerGameP dom s nP q pos o.1 tr (padWords O).1 (padWords O).2","let b ← innerGameP code.dom s code.nP code.q code.pos o.1 tr (padWords O).1 (padWords O).2")
    s=s.replace("""theorem value_repZP_le {N : ℕ} (dom : Fin N ↪ F) (s nP q : ℕ) (pos : F → Fin N) {nA : ℕ} (tr : Triple s)""","""theorem value_repZP_le {s : ℕ} (code : Veil.PadCode F s) {nA : ℕ} (tr : Triple s)""")
    s=s.replace("value p (repZP dom s nP q pos tr phase) ≤ value p (repZK dom s nP q pos tr phase)","value p (repZP code tr phase) ≤ value p (Veil.veil code tr phase)")
    s=s.replace("simp only [repZP, repZK,","simp only [repZP, Veil.veil,")
    s=s.replace("value_innerGameP_le dom s nP q pos o.1 tr","value_innerGameP_le code.dom s code.nP code.q code.pos o.1 tr")
    s=s.replace("""theorem value_repZP_perm {N : ℕ} (dom : Fin N ↪ F) (s nP q : ℕ) (pos : F → Fin N) {nA : ℕ} (tr : Triple s)""","""theorem value_repZP_perm {s : ℕ} (code : Veil.PadCode F s) {nA : ℕ} (tr : Triple s)""")
    s=s.replace("value p (repZP dom s nP q pos tr (phase.map fun o => (o.1 ∘ π, o.2))) = value p (repZP dom s nP q pos tr phase)","value p (repZP code tr (phase.map fun o => (o.1 ∘ π, o.2))) = value p (repZP code tr phase)")
    s=s.replace("value_innerGameP_perm dom s nP q pos π o.1 tr","value_innerGameP_perm code.dom s code.nP code.q code.pos π o.1 tr")
    s=s.replace("repZP T.dom T.np T.nP T.q T.pos T.tr","repZP T.code T.tr")
    s=s.replace("value_repZP_perm T.dom T.np T.nP T.q T.pos T.tr","value_repZP_perm T.code T.tr")
    s=s.replace("value_repZP_le T.dom T.np T.nP T.q T.pos T.tr","value_repZP_le T.code T.tr")
    s=s.replace("εInner T.N F T.q T.δ","T.code.error T.δ")
    s=s.replace("(`repZK` with `padWords` and `innerGameP`)","(`Veil.veil` with `padWords` and `innerGameP`)")
    return s
edit('Proofs/Flock/Soundness/Discharge/ZkLink/OracleP.lean',oraclep)
# Compose imports
for p in ['Proofs/Flock/Soundness/Discharge/ZkSession/Level0.lean','Proofs/Flock/Soundness/Discharge/ZkSession.lean']:
    def f(s):
        return s.replace("import Proofs.Flock.Soundness.Discharge.ZkSession.Compose\n","import Proofs.Veil\n")
    edit(p,f)
edit('Proofs/Flock/Soundness/Discharge/ZkLink/Compiled.lean',lambda s:s.replace("(`repZK` compiled)","(`Veil.veil` compiled)"))
edit('Proofs/Flock/SoundAtBridge/Statement.lean',lambda s:s.replace("under\n`ZkSession.Compose`;","under\n`Proofs.Veil`;"))
