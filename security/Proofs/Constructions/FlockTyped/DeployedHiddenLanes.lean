module

public import Proofs.Constructions.FlockTyped.DeployedHiddenPad
public import Proofs.Constructions.FlockTyped.DeployedOpeningForwardLoop
public import Proofs.Flock.Soundness.Discharge.ZkExec.VerdictLigRun

/-! Masked Flock's lane rounds in the deployed `Flock.Zk.ligerito`: the loop's body as the deployed verifier
elaborates it (`laneBodyZ`), and what a passed loop leaves (`lanes_runZ`): one K coin a round, the pair's two after
the last, independent, and the claim the blinded word's. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open _root_.Flock (F128 F256 LigeritoProof LState Transcript Poly LM)
open FlockSoundness.Refine
open FlockSoundness.Discharge.ZkExec (lane_vals kOf absorbK_ok label_ok absorbSlice_ok)

/-- The deployed lane rounds' body, as `Flock.Zk.ligerito` elaborates it. -/
def laneBodyZ (p : LigeritoProof) (sch : _root_.Flock.Schedule) (zl : _root_.Flock.Zk.Level0) :
    ℕ → Array F256 × F256 × F256 → LM (ForInStep (Array F256 × F256 × F256)) := fun j __s =>
  have initCh := __s.1
  have rho := __s.2
  do
  let r ← _root_.Flock.lift Transcript.sampleK
  have initCh : Array F256 := initCh.push r
  modify fun st =>
      { s := st.q.eval r, q := st.q, msg := st.msg, ood := st.ood, qn := st.qn, cn := st.cn, cbn := st.cbn,
        oods := st.oods, conss := st.conss }
  have __do_jp : Unit → F256 × F256 → LM (ForInStep (Array F256 × F256 × F256)) := fun __r rho => do
    let m ← _root_.Flock.nextMsg p
    modify fun st =>
        { s := st.s, q := Poly.ofMsg m st.s, msg := st.msg, ood := st.ood, qn := st.qn, cn := st.cn,
          cbn := st.cbn, oods := st.oods, conss := st.conss }
    pure (ForInStep.yield (initCh, rho))
  if (j + 1 == sch.k0) = true then do
      _root_.Flock.lift (Transcript.absorbK zl.msgs.e0)
      _root_.Flock.lift (Transcript.absorbK zl.msgs.e1)
      let __do_lift ← _root_.Flock.lift Transcript.sampleK
      let __do_lift_1 ← _root_.Flock.lift Transcript.sampleK
      have rho : F256 × F256 := (__do_lift, __do_lift_1)
      have __do_jp : Unit → LM (ForInStep (Array F256 × F256 × F256)) := fun __r => do
        _root_.Flock.lift (Transcript.label _root_.Flock.Zk.LABEL_CLOSE)
        _root_.Flock.lift (Transcript.absorbK zl.msgs.tPrime)
        _root_.Flock.lift (Transcript.absorbSlice (Array.foldl (fun acc v => (acc.push v.c0).push v.c1) #[] zl.msgs.ybar))
        let __r ←
          modify fun st =>
              { s := zl.msgs.tPrime, q := st.q, msg := st.msg, ood := st.ood, qn := st.qn, cn := st.cn,
                cbn := st.cbn, oods := st.oods, conss := st.conss }
        __do_jp __r rho
      if (!_root_.Flock.Zk.rhoIndependent rho) = true then do
          let __r ← throw "ligerito: ρ_0, ρ_1 dependent over F128"
          __do_jp __r
        else __do_jp ()
    else __do_jp () rho

/-- One passed iteration of the lane rounds: its K coin pushed, its message read; the last also the pair's two
coins, independent, and the blinded word's claim. -/
theorem laneBodyZ_ok (p : LigeritoProof) (sch : _root_.Flock.Schedule) (zl : _root_.Flock.Zk.Level0)
    (i : ℕ) (s : Array F256 × F256 × F256) (st : LState) (t : Transcript) (b : ForInStep (Array F256 × F256 × F256))
    (st' : LState) (t' : Transcript) (hb : laneBodyZ p sch zl i s st t = .ok ((b, st'), t')) :
    ∃ s', b = .yield s' ∧ t'.rounds = t.rounds ∧ t'.k = t.k + 1 + (if i + 1 = sch.k0 then 2 else 0) ∧
      (t.rounds[t.k]!).n = 2 ∧ s'.1 = s.1.push (kOf (t.rounds[t.k]!).coins) ∧ st'.msg = st.msg + 1 ∧
      st'.ood = st.ood ∧ st'.oods = st.oods ∧ st'.conss = st.conss ∧
      (st'.qn = st.qn ∧ st'.cn = st.cn ∧ st'.cbn = st.cbn) ∧
      (i + 1 = sch.k0 → (t.rounds[t.k + 1]!).n = 2 ∧ (t.rounds[t.k + 2]!).n = 2 ∧
        s'.2 = (kOf (t.rounds[t.k + 1]!).coins, kOf (t.rounds[t.k + 2]!).coins) ∧ st'.s = zl.msgs.tPrime ∧
        st'.q = Poly.ofMsg p.messages[st.msg]! zl.msgs.tPrime ∧ _root_.Flock.Zk.rhoIndependent s'.2 = true) := by
  unfold laneBodyZ at hb
  obtain ⟨r, tR, hR', hb⟩ := lift_bind hb
  obtain ⟨-, hnR, rfl, hrR, hkR⟩ := sampleK_ok hR'
  have hb := lmodify_bind hb
  try dsimp only at hb
  by_cases hj : i + 1 = sch.k0
  · rw [ite_eq_left (show (i + 1 == sch.k0) = true by simp [hj])] at hb
    obtain ⟨_, t₂, h₂, hb⟩ := lift_bind hb
    obtain ⟨f₂k, f₂r⟩ := absorbK_ok h₂
    obtain ⟨_, t₃, h₃, hb⟩ := lift_bind hb
    obtain ⟨f₃k, f₃r⟩ := absorbK_ok h₃
    obtain ⟨ρ₀, t₄, h₄, hb⟩ := lift_bind hb
    obtain ⟨-, hn₄, hρ₀, hr₄, hk₄⟩ := sampleK_ok h₄
    obtain ⟨ρ₁, t₅, h₅, hb⟩ := lift_bind hb
    obtain ⟨-, hn₅, hρ₁, hr₅, hk₅⟩ := sampleK_ok h₅
    try dsimp only at hb
    by_cases hρ : (!_root_.Flock.Zk.rhoIndependent (ρ₀, ρ₁)) = true
    · rw [ite_eq_left hρ] at hb
      obtain ⟨_, _, _, h0, _⟩ := lbind_ok hb
      cases h0
    rw [ite_eq_right hρ] at hb
    try simp only [pure_bind] at hb
    obtain ⟨_, t₆, h₆, hb⟩ := lift_bind hb
    obtain ⟨f₆k, f₆r⟩ := label_ok h₆
    obtain ⟨_, t₇, h₇, hb⟩ := lift_bind hb
    obtain ⟨f₇k, f₇r⟩ := absorbK_ok h₇
    obtain ⟨_, t₈, h₈, hb⟩ := lift_bind hb
    obtain ⟨f₈k, f₈r⟩ := absorbSlice_ok h₈
    have hb := lmodify_bind hb
    obtain ⟨m, t₉, hm, ⟨f₉k, f₉r⟩, hb⟩ := nextMsg_bind hb
    have hb := lmodify_bind hb
    obtain ⟨rfl, rfl, rfl⟩ := lpure_ok hb
    have e₃r : t₃.rounds = t.rounds := by rw [f₃r, f₂r, hrR]
    have e₄r : t₄.rounds = t.rounds := by rw [hr₄, e₃r]
    refine ⟨_, rfl, by rw [f₉r, f₈r, f₇r, f₆r, hr₅, hr₄, f₃r, f₂r, hrR], by rw [ite_eq_left hj]; omega, hnR,
      rfl, rfl, rfl, rfl, rfl, ⟨rfl, rfl, rfl⟩, fun _ => ⟨?_, ?_, ?_, rfl, ?_, by simpa using hρ⟩⟩
    · rw [show t.k + 1 = t₃.k by omega, ← e₃r]
      exact hn₄
    · rw [show t.k + 2 = t₄.k by omega, ← e₄r]
      exact hn₅
    · show (ρ₀, ρ₁) = _
      rw [hρ₀, hρ₁, e₃r, e₄r, show t₃.k = t.k + 1 by omega, show t₄.k = t.k + 2 by omega]
      rfl
    · rw [show p.messages[st.msg]! = m from getElem!_of_getElem? hm]
  · rw [ite_eq_right (show ¬ (i + 1 == sch.k0) = true by simp [hj])] at hb
    try simp only [pure_bind] at hb
    obtain ⟨m, t₉, -, ⟨f₉k, f₉r⟩, hb⟩ := nextMsg_bind hb
    have hb := lmodify_bind hb
    obtain ⟨rfl, rfl, rfl⟩ := lpure_ok hb
    exact ⟨_, rfl, by rw [f₉r, hrR], by rw [ite_eq_right hj]; omega, hnR, rfl, rfl, rfl, rfl, rfl,
      ⟨rfl, rfl, rfl⟩, fun h => absurd h hj⟩

/-- The pair's coins a passed lane loop leaves are independent. -/
theorem lanes_independent (p : LigeritoProof) (sch : _root_.Flock.Schedule) (zl : _root_.Flock.Zk.Level0) :
    ∀ n a s st t s' st' t', a + n = sch.k0 → 0 < n →
      forIn (List.range' a n) s (laneBodyZ p sch zl) st t = .ok ((s', st'), t') →
      _root_.Flock.Zk.rhoIndependent s'.2 = true
  | 0, _, _, _, _, _, _, _, _, h0, _ => absurd h0 (lt_irrefl 0)
  | 1, a, s, st, t, s', st', t', hK, _, h => by
    rw [List.range'_succ, List.forIn_cons] at h
    obtain ⟨b, st₁, t₁, h₁, h₂⟩ := lbind_ok h
    obtain ⟨s₁, rfl, -, -, -, -, -, -, -, -, -, hlast⟩ := laneBodyZ_ok p sch zl a s st t b st₁ t₁ h₁
    simp only [List.range'_zero, List.forIn_nil] at h₂
    obtain ⟨rfl, rfl, rfl⟩ := lpure_ok h₂
    exact (hlast (by omega)).2.2.2.2.2
  | n + 2, a, s, st, t, s', st', t', hK, _, h => by
    rw [List.range'_succ, List.forIn_cons] at h
    obtain ⟨b, st₁, t₁, h₁, h₂⟩ := lbind_ok h
    obtain ⟨s₁, rfl, -⟩ := laneBodyZ_ok p sch zl a s st t b st₁ t₁ h₁
    exact lanes_independent p sch zl (n + 1) (a + 1) s₁ st₁ t₁ s' st' t' (by omega) (by omega) h₂

/-- **The deployed lane rounds**: from round t.k, one K coin a round and its message, then the pair's two coins,
independent; the claim is the blinded word's, its polynomial on the last lane message. -/
theorem lanes_runZ (p : LigeritoProof) (sch : _root_.Flock.Schedule) (zl : _root_.Flock.Zk.Level0)
    (hk0 : 1 ≤ sch.k0) (s s' : Array F256 × F256 × F256) (st st' : LState) (t t' : Transcript)
    (h : forIn (List.range' 0 sch.k0) s (laneBodyZ p sch zl) st t = .ok ((s', st'), t')) :
    t'.rounds = t.rounds ∧ t'.k = t.k + sch.k0 + 2 ∧ (∀ j < sch.k0 + 2, (t.rounds[t.k + j]!).n = 2) ∧
      s'.1.toList = s.1.toList ++ (consumed t.rounds t.k (t.k + sch.k0)).map kOf ∧
      s'.2 = (kOf (t.rounds[t.k + sch.k0]!).coins, kOf (t.rounds[t.k + sch.k0 + 1]!).coins) ∧
      st'.s = zl.msgs.tPrime ∧ st'.q = Poly.ofMsg p.messages[st.msg + sch.k0 - 1]! zl.msgs.tPrime ∧
      st'.msg = st.msg + sch.k0 ∧ st'.ood = st.ood ∧ st'.oods = st.oods ∧ st'.conss = st.conss ∧
      _root_.Flock.Zk.rhoIndependent s'.2 = true ∧ st'.qn = st.qn ∧ st'.cn = st.cn ∧ st'.cbn = st.cbn := by
  obtain ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11⟩ := lane_vals p zl.msgs.tPrime (laneBodyZ p sch zl) sch.k0
    (fun i s st t b st' t' _ hb => by
      obtain ⟨s', hb', h1, h2, h3, h4, h5, h6, h7, h8, -, h9⟩ := laneBodyZ_ok p sch zl i s st t b st' t' hb
      exact ⟨s', hb', h1, h2, h3, h4, h5, h6, h7, h8, fun hi => by
        obtain ⟨a1, a2, a3, a4, a5, -⟩ := h9 hi; exact ⟨a1, a2, a3, a4, a5⟩⟩) sch.k0 0 s st t s' st' t'
      (by omega) (by omega) h
  have hc := FlockSoundness.Discharge.ZkExec.lforIn_inv' (laneBodyZ p sch zl)
    (fun st₁ _ => st₁.qn = st.qn ∧ st₁.cn = st.cn ∧ st₁.cbn = st.cbn) sch.k0 (fun i s₁ st₁ t₁ b st₂ t₂ _ hI hb => by
      obtain ⟨-, -, -, -, -, -, -, -, -, -, ⟨e1, e2, e3⟩, -⟩ := laneBodyZ_ok p sch zl i s₁ st₁ t₁ b st₂ t₂ hb
      exact ⟨e1.trans hI.1, e2.trans hI.2.1, e3.trans hI.2.2⟩) sch.k0 0 s st t s' st' t' (by omega) ⟨rfl, rfl, rfl⟩ h
  exact ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11,
    lanes_independent p sch zl sch.k0 0 s st t s' st' t' (by omega) (by omega) h, hc⟩

end Constructions.FlockTyped.Deployed
