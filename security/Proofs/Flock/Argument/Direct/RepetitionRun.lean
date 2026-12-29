import Proofs.Flock.Argument.Direct.LincheckRun
import Proofs.Flock.Argument.Direct.MaskedRun
import Proofs.Flock.Argument.Direct.RingSwitchRun
import Proofs.Flock.Argument.Direct.OpeningRun
import Proofs.Flock.Argument.Direct.InnerRun
import Proofs.Flock.Argument.Prover.Repetition

/-!
# The verifier's repetition reads what the honest prover's repetition sent

`repRun`: the verifier's repetition on its transcript, the sumchecks, the ring switch, the opening and the variant's
close, as `repCheck` runs them from the stream's rounds; `repTo` the same up to the opening's final check, and `Settles`
that the final check accepts at the state `repTo` reaches on the prover's rounds.

`plain_repetition_mirror` and `masked_repetition_mirror`: wherever the honest prover's repetition (`Prover.repetition`
at `plainSide` or `maskedSide`) returns, the verifier's repetition, run on the rounds it recorded, mirrors its transcript,
where the final check accepts (`Settles`). The masked close (`closing_mirror`) reads the record the prover's opening
returned, which is the final check's (`settle_record`). `plain_repetition_accepts` and `masked_repetition_accepts` are
the same at the deployed prover model's repetitions (`FlockComplete.repP`, `repPZk`).
-/

set_option autoImplicit false

namespace FlockArgument.Direct

open Flock Transcript
open Verity.Local (steps)
open FlockSoundness.Refine (bind_run)
open Verity.Flock.Argument
open Verity.Flock.Argument.Prover (Channel Talk Sent OM Commit)
open Verity.Flock.Argument.Verifier (Variant sumcheckClaims ligeritoOf openingStart openingInit settle Lanes
  maskedReducing plainReducing)

section Verifier

variable (v : Variant) (st : Setup) (sch : _root_.Flock.Schedule × Nat) (r : Nat) (extras : Array Claim) (p : v.Proof)

/-- **The verifier's repetition** on its transcript, as `repCheck` runs it. -/
def repRun : TM Unit := do
  let red ← Verifier.sumchecks (v.held st sch.1) (v.reducing st) (v.pads p) (v.inner p)
  let sw ← _root_.Flock.ringSwitch st.m (sumcheckClaims v st p red ++ extras) (v.inner p).ringSwitches
  let op ← Verifier.opening (v.hide sch.2 r p) st.merkle sch.1 sw.1 (v.inner p).cap (ligeritoOf v p) (_root_.Flock.basis sw.2)
  v.close st sch.1 p red op

/-- The verifier's repetition up to the opening's final check: what the check reads. -/
def repTo : TM ((F128 × Array Switched) × (Lanes × Array (Array F256)) × LState) := do
  let red ← Verifier.sumchecks (v.held st sch.1) (v.reducing st) (v.pads p) (v.inner p)
  let sw ← _root_.Flock.ringSwitch st.m (sumcheckClaims v st p red ++ extras) (v.inner p).ringSwitches
  let x ← openingTo (v.hide sch.2 r p) st.merkle sch.1 sw.1 (v.inner p).cap (ligeritoOf v p)
  return (sw, x)

/-- **The final check accepts** at the state the verifier's run, from `s₀` on the rounds of `t`, reaches. -/
def Settles (s₀ t : Transcript) : Prop :=
  ∀ x u, repTo v st sch r extras p (view t.rounds s₀) = .ok (x, u) →
    ∃ rec, (settle sch.1 x.1.1 (ligeritoOf v p) (_root_.Flock.basis x.1.2) x.2.1.1 x.2.1.2).run x.2.2 = pure (rec, x.2.2)

theorem run_bind_error {α β : Type} {x : TM α} {f : α → TM β} {u : Transcript} {e : String} (h : x u = .error e) :
    (x >>= f) u = .error e := by
  show (do let (a, s) ← x u; f a s) = _
  rw [h]
  rfl

/-- What the final check records, where it accepts: level 0's first sample, its lanes' coins and their pair. -/
theorem settle_record {sch : _root_.Flock.Schedule} {T : F128} {P : LigeritoProof} {basisAt : Array F256 → Nat → Array F256}
    {lanes : Lanes} {levels : Array (Array F256)} {st st' : LState} {rec : Zk.L0Rec}
    (h : (settle sch T P basisAt lanes levels).run st = pure (rec, st')) :
    rec = ⟨T, #[((st.oods[0]!).beta, P.oodValues[0]!)], lanes.1, lanes.2⟩ := by
  have e : (settle sch T P basisAt lanes levels).run st =
      (Verifier.finalCheck (fun _ => Pure.pure ()) P basisAt sch.n (Verifier.lastSize sch) lanes.1 levels >>= fun _ =>
        (Pure.pure ⟨T, #[((st.oods[0]!).beta, P.oodValues[0]!)], lanes.1, lanes.2⟩ : LM Zk.L0Rec)).run st := by
    rw [Verifier.finalCheck_done]
    unfold settle Verifier.finalCheck
    simp only [StateT.run_bind, StateT.run_get, pure_bind]
  rw [e, StateT.run_bind] at h
  have h' := congrFun h ⟨#[], 0, ByteArray.empty⟩
  cases e₁ : (Verifier.finalCheck (fun _ => Pure.pure ()) P basisAt sch.n (Verifier.lastSize sch) lanes.1 levels).run st
    ⟨#[], 0, ByteArray.empty⟩ with
  | error err =>
    rw [run_bind_error e₁] at h'
    cases h'
  | ok q =>
    rw [bind_run e₁] at h'
    have := (Prod.mk.inj (Prod.mk.inj (Except.ok.inj h')).1).1
    exact this.symm

end Verifier

section Prover

open FlockComplete.Replay FlockLevel3 FlockSoundness FlockSoundness.Refine

variable {C : Type} (ch : Channel C)

/-- A peeled `bare`: the opening's prover run from the transcript alone. -/
theorem go_bare_ok {α : Type} {x : OM C α} {t t' : Transcript} {c c' : C} {a : α}
    (h : Verity.Local.go (Prover.bare x) (t, c) = .ok ((a, t'), c')) :
    ∃ s', Verity.Local.go x ({ transcript := t }, c) = .ok ((a, s'), c') ∧ t' = s'.transcript := by
  change ((fun r => (r.1, r.2.transcript)) <$> x.run { transcript := t }).run c = _ at h
  rw [StateT.run_map] at h
  change _ = Except.ok _ at h
  cases e : (x.run { transcript := t }).run c with
  | error _ => rw [e] at h; cases h
  | ok r =>
    rw [e] at h
    cases h
    exact ⟨r.1.2, e, rfl⟩

/-- The verifier's run of a pairing, on the rounds the prover recorded. -/
theorem Mirrors.run {α : Type} {y : TM α} {s t : Transcript} {v : α} (h : Mirrors y s v t) (hs : Synced s) :
    y (view t.rounds s) = .ok (v, view t.rounds t) :=
  (h hs).2.2 t.rounds (Reads.refl _)

open Verity.Flock.Argument.Prover (plainSide repetition) in
/-- **The verifier's repetition reads the honest prover's**, for Flock: wherever the honest repetition returns from a
synced transcript, at good coins (`hco`: no zerocheck outer coin is one, and each claim the ring switch opens is met by
its vector), the verifier's repetition on the rounds it recorded mirrors its transcript, wherever its final check
accepts at the state its run reaches (`hfin`). -/
theorem plain_repetition_mirror (st : Setup) (sch : _root_.Flock.Schedule) (salts : Array (Array ByteArray))
    (tr : Prover.Trace) (g : Array F128) (cm : Commit) (prior : Array (List F128)) (extras : Array Claim) (pad r : Nat)
    (hm : 14 ≤ st.m) (hk : st.kLog = st.fold.kLog) (hab : ∀ i < 2 ^ st.m, (tr.az[i]! && tr.bz[i]!) = tr.z[i]!)
    (S : Model.Statement) (hc : FoldRealizes st.fold S)
    (hfd : ∀ (α β : F128) (lw ρ ts v : Array F128), st.fold.fold α lw ρ = .ok v → ∃ w, st.fold.folded α β lw ρ ts = .ok w)
    (hmS : st.m = S.m) (w : Model.Witness S.m) (hpin : ∀ o, S.block w o S.pin = 1)
    (hz : ∀ a : Fin (2 ^ S.m), Zc.bitF tr.z a.val = ((w a).val : FlockLevel3.GF128))
    (ha : ∀ a : Fin (2 ^ S.m), Zc.bitF tr.az a.val = ((aVec S w a).val : FlockLevel3.GF128))
    (hb : ∀ a : Fin (2 ^ S.m), Zc.bitF tr.bz a.val = ((bVec S w a).val : FlockLevel3.GF128))
    (hL : 2 ≤ sch.levels.size) (hr : ∀ i < sch.levels.size - 1, ¬ Verifier.remaining sch i < 4)
    (hr' : ∀ i, i + 1 < sch.levels.size - 1 → ¬ Verifier.remaining sch i - 4 + 1 < 4)
    (hopens : Opens st.merkle sch salts)
    (hM0 : ∀ coins, merkleCheck st.merkle cm.cap (Verifier.lvl sch 0).cap (Verifier.lvl sch 0).d
      (positions (Verifier.lvl sch 0) coins)
      (Prover.openings st.merkle cm ((Verifier.lvl sch 0).d - (Verifier.lvl sch 0).cap)
        (Verifier.queryCount (Verifier.lvl sch 0)) (positions (Verifier.lvl sch 0) coins)).rows
      (Prover.openings st.merkle cm ((Verifier.lvl sch 0).d - (Verifier.lvl sch 0).cap)
        (Verifier.queryCount (Verifier.lvl sch 0)) (positions (Verifier.lvl sch 0) coins)).siblings
      (Prover.openings st.merkle cm ((Verifier.lvl sch 0).d - (Verifier.lvl sch 0).cap)
        (Verifier.queryCount (Verifier.lvl sch 0)) (positions (Verifier.lvl sch 0) coins)).salts
      (2 ^ (Verifier.lvl sch 0).lanes) = .ok ())
    {s : Talk C} {P : _root_.Flock.Proof} {t : Transcript} {c' : C} (hs : Synced s.1)
    (h : Verity.Local.go (repetition ch st sch (plainSide ch st sch salts) tr g cm prior extras) s = .ok ((P, t), c'))
    (hco : ∀ red u c₀, Verity.Local.go (Prover.reduce ch Prover.clear (maskedReducing st) none (Prover.flat cm.cap) tr) s =
        .ok ((red, u), c₀) → (∀ k < red.zc.rRest.size, red.zc.rRest[k]! ≠ 1) ∧
      ∀ c ∈ Prover.claimsOf (maskedReducing st) red extras, dot (wOf c) (Prover.switchVec tr c) = c.value)
    (hyr : P.ligerito.finalProof.yr.size = 2 ^ (Verifier.remaining sch (sch.levels.size - 2) - 4 + 1))
    (hfin : Settles Verifier.plain st (sch, pad) r extras P s.1 t) :
    Mirrors (repRun Verifier.plain st (sch, pad) r extras P) s.1 () t := by
  unfold repetition Prover.phases at h
  simp only [bind_assoc, pure_bind] at h
  obtain ⟨⟨⟨red, t₁⟩, c₁⟩, h₁, k₁⟩ := go_bind_ok h
  clear h
  obtain ⟨⟨⟨out, t₂⟩, c₂⟩, h₂, k₂⟩ := go_bind_ok k₁
  obtain ⟨⟨⟨l, t₃⟩, c₃⟩, h₃, k₃⟩ := go_bind_ok k₂
  obtain ⟨rfl, rfl, rfl⟩ := go_pure_ok k₃
  obtain ⟨s', h₄, rfl⟩ := go_bare_ok h₃
  obtain ⟨⟨⟨lg, s₅⟩, c₅⟩, h₅, k₅⟩ := go_bind_ok' h₄
  obtain ⟨rfl, rfl, rfl⟩ := go_pure_ok' k₅
  obtain ⟨hco₁, hco₂⟩ := hco _ _ _ h₁
  have hred : plainReducing st = maskedReducing st := by simp [plainReducing, maskedReducing, hk]
  obtain ⟨vred, m₁, -, hz', hl', hw', hc'⟩ := sumchecks_complete ch (maskedReducing st) (clear_undoes _ _) none
    (Prover.flat cm.cap) tr hm hk hab S hc hfd hmS w hpin hz ha hb h₁ hco₁
    (Prover.proofFrom st.merkle sch cm red out lg) rfl rfl rfl
  have m₂ := plain_ringSwitch_accepts ch st (maskedReducing st) rfl rfl prior tr red extras hco₂ vred hz' hl' hw' hc' h₂
    (Prover.proofFrom st.merkle sch cm red out lg) rfl
  obtain ⟨lanes, levels, stF, m₃, hacc⟩ := plain_opening_mirror ch st.merkle sch salts out.2.1 cm g
    (Prover.basisVals out.2.2 (st.m - 7)) (_root_.Flock.basis out.2.2) h₅ ⟨rfl, rfl, rfl, rfl, rfl⟩ hL hr hr' hopens hM0
    hyr
  have m₁' : Mirrors (Verifier.sumchecks Verifier.clear (plainReducing st) none
      (Prover.proofFrom st.merkle sch cm red out lg)) s.1 vred t₁ := by
    rw [hred]; exact m₁
  have hto : Mirrors (repTo Verifier.plain st (sch, pad) r extras (Prover.proofFrom st.merkle sch cm red out lg)) s.1 (out.2, (lanes, levels), stF) _ :=
    m₁'.bind (m₂.bind (m₃.bind (Mirrors.pure _ _)))
  obtain ⟨rec, hrec⟩ := hfin _ _ (hto.run hs)
  exact m₁'.bind (m₂.bind ((hacc rec hrec).bind (Mirrors.pure _ _)))

theorem go_get_ok {s : Talk C} {v t : Transcript} {c : C}
    (h : Verity.Local.go (get : Prover.PM C Transcript) s = .ok ((v, t), c)) : v = s.1 ∧ t = s.1 ∧ c = s.2 := by
  cases h
  exact ⟨rfl, rfl, rfl⟩

/-- **The masked close reads the honest prover's**: where the deployed replay of the sumchecks, on the rounds the
prover holds at its close, is the verifier's, the verifier's close, at the record the prover's opening returned,
mirrors the prover's inner proof on the pads' commitment. -/
theorem closing_mirror (st : Setup) (sch : _root_.Flock.Schedule) (dom : ByteArray) (pads : FlockComplete.PadsZk)
    (hp : PadShape (Zk.PadLayout.new st.m st.kLog sch.k0) pads) (salt : Nat → ByteArray) (p : _root_.Flock.Proof)
    (e : Zk.Level0Msgs × Zk.L0Rec) (red : Verifier.Reduced Zk.Lin) {s : Talk C} {zp : Zk.ZkProof} {t : Transcript}
    {c : C}
    (h : Verity.Local.go (Prover.closing ch st (Zk.PadLayout.new st.m st.kLog sch.k0) dom pads (Prover.padsCommitted pads salt)
      p e) s = .ok ((zp, t), c)) :
    zp = ⟨p, e.1, zp.inner⟩ ∧ zp.inner.root = (Prover.padsCommitted pads salt).root ∧
      ((∃ u, (Zk.replay st (Zk.PadLayout.new st.m st.kLog sch.k0) p (Prover.padsCommitted pads salt).root).run
        (Transcript.init s.1.rounds dom) = .ok (red.replayed st.m st.kLog, u)) →
      Mirrors (Verifier.masked.close st sch zp red e.2) s.1 () t) := by
  unfold Prover.closing at h
  obtain ⟨⟨⟨tt, t₁⟩, c₁⟩, h₁, k₁⟩ := go_bind_ok h
  clear h
  obtain ⟨rfl, rfl, rfl⟩ := go_get_ok h₁
  obtain ⟨⟨⟨cons, t₂⟩, c₂⟩, h₂, k₂⟩ := go_bind_ok k₁
  obtain ⟨hcons, rfl, rfl⟩ := mirror_liftM h₂
  obtain ⟨⟨⟨inner, t₃⟩, c₃⟩, h₃, k₃⟩ := go_bind_ok k₂
  obtain ⟨rfl, rfl, rfl⟩ := go_pure_ok k₃
  obtain ⟨hroot, hin⟩ := inner_mirror ch _ pads hp salt _ _ h₃
  refine ⟨rfl, hroot, fun ⟨u, hu⟩ => ?_⟩
  unfold Prover.constraintsOf at hcons
  simp only [hu] at hcons
  cases hl : Zk.ligeritoConstraints (Zk.PadLayout.new st.m st.kLog sch.k0) e.2 p.ligerito e.1 with
  | error err =>
    simp only [hl, bind, Except.bind] at hcons
    cases hcons
  | ok lanes =>
    simp only [hl, bind, Except.bind, pure, Except.pure, Except.ok.injEq] at hcons
    subst hcons
    unfold Variant.close
    dsimp only [Verifier.masked]
    refine Mirrors.lift hl ?_
    rw [Verifier.verifyInner_eq]
    exact hin

open Verity.Flock.Argument.Prover (maskedSide repetition Masking) in
/-- **The verifier's repetition reads the honest prover's**, for masked Flock: wherever the honest masked repetition
returns from the start of its transcript, on pads of their shape whose `h_ab = h_a·h_b`, at good coins (`hco`), the
verifier's repetition on the rounds it recorded mirrors its transcript, wherever its final check accepts at the state its
run reaches (`hfin`). -/
theorem masked_repetition_mirror (st : Setup) (sch : _root_.Flock.Schedule) (salts : Array (Array ByteArray))
    (mk : Masking) (words : Array (List F128) → Bool) (dom : ByteArray) (pads : FlockComplete.PadsZk)
    (salt : Nat → ByteArray) (tr : Prover.Trace) (g : Array F128) (cm : Commit) (prior : Array (List F128))
    (extras : Array Claim) (pad r : Nat)
    (hlay : mk.lay = Zk.PadLayout.new st.m st.kLog sch.k0) (hh : mk.h = pads.h) (hp : PadShape mk.lay pads)
    (hpad : pads.h[mk.lay.hab]! = pads.h[mk.lay.fa]! * pads.h[mk.lay.fb]!) (hn : st.m - 6 ≤ mk.lay.nMlv)
    (hn' : st.kLog - 6 ≤ mk.lay.nLc)
    (hm : 14 ≤ st.m) (hk : st.kLog = st.fold.kLog) (hab : ∀ i < 2 ^ st.m, (tr.az[i]! && tr.bz[i]!) = tr.z[i]!)
    (S : Model.Statement) (hc : FoldRealizes st.fold S)
    (hfd : ∀ (α β : F128) (lw ρ ts v : Array F128), st.fold.fold α lw ρ = .ok v → ∃ w, st.fold.folded α β lw ρ ts = .ok w)
    (hmS : st.m = S.m) (w : Model.Witness S.m) (hpin : ∀ o, S.block w o S.pin = 1)
    (hz : ∀ a : Fin (2 ^ S.m), Zc.bitF tr.z a.val = ((w a).val : FlockLevel3.GF128))
    (ha : ∀ a : Fin (2 ^ S.m), Zc.bitF tr.az a.val = ((aVec S w a).val : FlockLevel3.GF128))
    (hb : ∀ a : Fin (2 ^ S.m), Zc.bitF tr.bz a.val = ((bVec S w a).val : FlockLevel3.GF128))
    (hk0 : 1 ≤ sch.k0) (hL : 2 ≤ sch.levels.size) (hr : ∀ i < sch.levels.size - 1, ¬ Verifier.remaining sch i < 4)
    (hr' : ∀ i, i + 1 < sch.levels.size - 1 → ¬ Verifier.remaining sch i - 4 + 1 < 4)
    (hopens : Opens st.merkle sch salts)
    (hM0 : ∀ coins, merkleCheck st.merkle cm.cap (Verifier.lvl sch 0).cap (Verifier.lvl sch 0).d
      (positions (Verifier.lvl sch 0) coins)
      (Prover.openings st.merkle cm ((Verifier.lvl sch 0).d - (Verifier.lvl sch 0).cap)
        (Verifier.queryCount (Verifier.lvl sch 0)) (positions (Verifier.lvl sch 0) coins)).rows
      (Prover.openings st.merkle cm ((Verifier.lvl sch 0).d - (Verifier.lvl sch 0).cap)
        (Verifier.queryCount (Verifier.lvl sch 0)) (positions (Verifier.lvl sch 0) coins)).siblings
      (Prover.openings st.merkle cm ((Verifier.lvl sch 0).d - (Verifier.lvl sch 0).cap)
        (Verifier.queryCount (Verifier.lvl sch 0)) (positions (Verifier.lvl sch 0) coins)).salts
      (2 ^ (Verifier.lvl sch 0).lanes + Zk.EXTRA_LANES) = .ok ())
    {s : Talk C} {zp : Zk.ZkProof} {t : Transcript} {c' : C} (hs : s.1 = Transcript.init #[] dom)
    (h : Verity.Local.go (repetition ch st sch (maskedSide ch st sch salts mk words dom pads
      (Prover.padsCommitted pads salt)) tr g cm prior extras) s = .ok ((zp, t), c'))
    (hco : ∀ red u c₀, Verity.Local.go (Prover.reduce ch (Prover.behind mk.lay mk.h) (maskedReducing st)
        (some (Prover.padsCommitted pads salt).root) (Prover.flat cm.cap) tr) s = .ok ((red, u), c₀) →
      (∀ k < red.zc.rRest.size, red.zc.rRest[k]! ≠ 1) ∧
      ∀ c ∈ Prover.claimsOf (maskedReducing st) red extras, dot (wOf c) (Prover.switchVec tr c) = c.value)
    (hshape : (zp.level0.ybar.size == pad && decide (r < Zk.EXTRA_LANES / 2)) = true)
    (hyr : zp.proof.ligerito.finalProof.yr.size = 2 ^ (Verifier.remaining sch (sch.levels.size - 2) - 4 + 1))
    (hfin : Settles Verifier.masked st (sch, pad) r extras zp s.1 t) :
    Mirrors (repRun Verifier.masked st (sch, pad) r extras zp) s.1 () t := by
  have hsy : Synced s.1 := by rw [hs]; rfl
  unfold repetition Prover.phases at h
  simp only [bind_assoc, pure_bind] at h
  obtain ⟨⟨⟨red, t₁⟩, c₁⟩, h₁, k₁⟩ := go_bind_ok h
  clear h
  obtain ⟨⟨⟨out, t₂⟩, c₂⟩, h₂, k₂⟩ := go_bind_ok k₁
  obtain ⟨⟨⟨l, t₃⟩, c₃⟩, h₃, k₃⟩ := go_bind_ok k₂
  obtain ⟨s', h₄, rfl⟩ := go_bare_ok h₃
  obtain ⟨hco₁, hco₂⟩ := hco _ _ _ h₁
  rcases l with ⟨lg, msgs, rec₀⟩
  dsimp only [maskedSide] at h₄ k₃
  rw [hlay] at k₃
  set P' := Prover.proofFrom st.merkle sch cm red out lg with hP'
  obtain ⟨vred, m₁, -, hz', hl', -, -⟩ := masked_sumchecks_accepts ch (maskedReducing st) mk.lay mk.h
    (by rw [hh, hp.len]) hn hn' (by rw [hh]; exact hpad) _ _ tr hm hk hab S hc hfd hmS w hpin hz ha hb h₁ hco₁ P' rfl rfl
    rfl
  obtain ⟨hzp, hroot, hclose⟩ := closing_mirror ch st sch dom pads (hlay ▸ hp) salt P' (msgs, rec₀) vred k₃
  cases zp with
  | mk zP zl₀ zin =>
  injection hzp with e₁ e₂
  subst e₁
  have e₂' := e₂.symm
  subst e₂'
  have m₂ := masked_ringSwitch_accepts ch st mk.lay mk.h (maskedReducing st) rfl rfl (some words) prior tr red extras
    hco₂ vred hz' hl' h₂ ⟨P', msgs, zin⟩ rfl
  obtain ⟨lanes, levels, stF, m₃, hrec, hacc⟩ := masked_opening_mirror ch mk ⟨pad, r, msgs⟩ st.merkle sch salts out.2.1
    cm g _ (_root_.Flock.basis out.2.2) h₄ rfl hshape ⟨rfl, rfl, rfl, rfl, rfl⟩ hk0 hL hr hr' hopens hM0 hyr
  have m₁' : Mirrors (Verifier.sumchecks (Verifier.behind (Zk.PadLayout.new st.m st.kLog sch.k0)) (maskedReducing st)
      (some zin.root) P') s.1 vred t₁ := by
    rw [hroot, ← hlay]
    exact m₁
  have hsy₁ := (m₁ hsy).2.1
  have hsy₂ := (m₂ hsy₁).2.1
  have hto : Mirrors (repTo Verifier.masked st (sch, pad) r extras ⟨P', msgs, zin⟩) s.1 (out.2, (lanes, levels), stF)
      s'.transcript := m₁'.bind (m₂.bind (m₃.bind (Mirrors.pure _ _)))
  have hred : ∃ u, (Zk.replay st (Zk.PadLayout.new st.m st.kLog sch.k0) P' (Prover.padsCommitted pads salt).root).run
      (Transcript.init s'.transcript.rounds dom) = .ok (vred.replayed st.m st.kLog, u) := by
    refine ⟨view s'.transcript.rounds t₁, ?_⟩
    rw [Verifier.masked_sumchecks, ← hlay]
    have hpre : t₁.rounds.toList <+: s'.transcript.rounds.toList := (m₂ hsy₁).1.trans (m₃ hsy₂).1
    have e := ((m₁.map (f := Verifier.Reduced.replayed st.m st.kLog)) hsy).2.2 s'.transcript.rounds ((Reads.refl _).of_prefix hpre)
    rw [hs] at e
    exact e
  have mc := hclose hred
  have hsy₃ := (m₃ hsy₂).2.1
  obtain ⟨rec, hset⟩ := hfin _ _ ((hto hsy).2.2 t.rounds ((Reads.refl _).of_prefix (mc hsy₃).1))
  have hre : rec = rec₀ := (settle_record hset).trans (hrec hsy₂).symm
  subst hre
  exact m₁'.bind (m₂.bind ((hacc rec hset).bind mc))

end Prover

section Deployed

open FlockComplete.Replay FlockLevel3 FlockSoundness FlockSoundness.Refine
open Verity.Flock.Argument.Prover (Masking)

variable {C : Type} (ch : Channel C)

/-- **The verifier's repetition accepts the deployed prover model's**, for Flock: `plain_repetition_mirror` at the
model's repetition (`FlockComplete.repP`, by `repP_eq`). -/
theorem plain_repetition_accepts {hs : Hashes (StateT C V)} (st : Setup) (sch : _root_.Flock.Schedule)
    (hashed : FlockArgument.Prover.Hashed hs st.merkle) (tr : Prover.Trace) (g : Array F128) (cm : Commit) (extras : Array Claim)
    (salt : Nat → Nat → ByteArray) (nonce : Nat → Nat → UInt64) (pad r : Nat)
    (hm : 14 ≤ st.m) (hk : st.kLog = st.fold.kLog) (hab : ∀ i < 2 ^ st.m, (tr.az[i]! && tr.bz[i]!) = tr.z[i]!)
    (S : Model.Statement) (hc : FoldRealizes st.fold S)
    (hfd : ∀ (α β : F128) (lw ρ ts v : Array F128), st.fold.fold α lw ρ = .ok v → ∃ w, st.fold.folded α β lw ρ ts = .ok w)
    (hmS : st.m = S.m) (w : Model.Witness S.m) (hpin : ∀ o, S.block w o S.pin = 1)
    (hz : ∀ a : Fin (2 ^ S.m), Zc.bitF tr.z a.val = ((w a).val : FlockLevel3.GF128))
    (ha : ∀ a : Fin (2 ^ S.m), Zc.bitF tr.az a.val = ((aVec S w a).val : FlockLevel3.GF128))
    (hb : ∀ a : Fin (2 ^ S.m), Zc.bitF tr.bz a.val = ((bVec S w a).val : FlockLevel3.GF128))
    (hL : 2 ≤ sch.levels.size) (hr : ∀ i < sch.levels.size - 1, ¬ Verifier.remaining sch i < 4)
    (hr' : ∀ i, i + 1 < sch.levels.size - 1 → ¬ Verifier.remaining sch i - 4 + 1 < 4)
    (hopens : Opens st.merkle sch (Prover.fitted st.merkle sch salt))
    (hM0 : ∀ coins, merkleCheck st.merkle cm.cap (Verifier.lvl sch 0).cap (Verifier.lvl sch 0).d
      (positions (Verifier.lvl sch 0) coins)
      (Prover.openings st.merkle cm ((Verifier.lvl sch 0).d - (Verifier.lvl sch 0).cap)
        (Verifier.queryCount (Verifier.lvl sch 0)) (positions (Verifier.lvl sch 0) coins)).rows
      (Prover.openings st.merkle cm ((Verifier.lvl sch 0).d - (Verifier.lvl sch 0).cap)
        (Verifier.queryCount (Verifier.lvl sch 0)) (positions (Verifier.lvl sch 0) coins)).siblings
      (Prover.openings st.merkle cm ((Verifier.lvl sch 0).d - (Verifier.lvl sch 0).cap)
        (Verifier.queryCount (Verifier.lvl sch 0)) (positions (Verifier.lvl sch 0) coins)).salts
      (2 ^ (Verifier.lvl sch 0).lanes) = .ok ())
    {s : Talk C} {P : _root_.Flock.Proof} {t : Transcript} {c' : C} (hsy : Synced s.1)
    (h : Verity.Local.go (FlockComplete.repP ch hs st sch tr g cm extras salt nonce) s = .ok ((P, t), c'))
    (hco : ∀ red u c₀, Verity.Local.go (Prover.reduce ch Prover.clear (maskedReducing st) none (Prover.flat cm.cap) tr) s =
        .ok ((red, u), c₀) → (∀ k < red.zc.rRest.size, red.zc.rRest[k]! ≠ 1) ∧
      ∀ c ∈ Prover.claimsOf (maskedReducing st) red extras, dot (wOf c) (Prover.switchVec tr c) = c.value)
    (hyr : P.ligerito.finalProof.yr.size = 2 ^ (Verifier.remaining sch (sch.levels.size - 2) - 4 + 1))
    (hfin : Settles Verifier.plain st (sch, pad) r extras P s.1 t) :
    Mirrors (repRun Verifier.plain st (sch, pad) r extras P) s.1 () t := by
  rw [FlockArgument.Prover.repP_eq ch st sch hashed hL tr g cm extras #[] salt nonce] at h
  exact plain_repetition_mirror ch st sch _ tr g cm #[] extras pad r hm hk hab S hc hfd hmS w hpin hz ha hb hL hr hr'
    hopens hM0 hsy h hco hyr hfin

/-- **The verifier's repetition accepts the deployed prover model's**, for masked Flock: `masked_repetition_mirror` at
the model's repetition (`FlockComplete.repPZk`, by `repPZk_eq`), on the pads' commitment. -/
theorem masked_repetition_accepts (st : Setup) (sch : _root_.Flock.Schedule) (named : st.merkle.Named) (mk : Masking)
    (dom : ByteArray) (pads : FlockComplete.PadsZk) (salt₀ : Nat → ByteArray) (tr : Prover.Trace) (g : Array F128)
    (cm : Commit) (extras : Array Claim) (salt : Nat → Nat → ByteArray) (nonce : Nat → Nat → UInt64)
    (prior : Array (List F128)) (words : List Nat) (pad r : Nat)
    (hlay : mk.lay = Zk.PadLayout.new st.m st.kLog sch.k0) (hh : mk.h = pads.h) (hp : PadShape mk.lay pads)
    (hpad : pads.h[mk.lay.hab]! = pads.h[mk.lay.fa]! * pads.h[mk.lay.fb]!) (hn : st.m - 6 ≤ mk.lay.nMlv)
    (hn' : st.kLog - 6 ≤ mk.lay.nLc)
    (hm : 14 ≤ st.m) (hk : st.kLog = st.fold.kLog) (hab : ∀ i < 2 ^ st.m, (tr.az[i]! && tr.bz[i]!) = tr.z[i]!)
    (S : Model.Statement) (hc : FoldRealizes st.fold S)
    (hfd : ∀ (α β : F128) (lw ρ ts v : Array F128), st.fold.fold α lw ρ = .ok v → ∃ w, st.fold.folded α β lw ρ ts = .ok w)
    (hmS : st.m = S.m) (w : Model.Witness S.m) (hpin : ∀ o, S.block w o S.pin = 1)
    (hz : ∀ a : Fin (2 ^ S.m), Zc.bitF tr.z a.val = ((w a).val : FlockLevel3.GF128))
    (ha : ∀ a : Fin (2 ^ S.m), Zc.bitF tr.az a.val = ((aVec S w a).val : FlockLevel3.GF128))
    (hb : ∀ a : Fin (2 ^ S.m), Zc.bitF tr.bz a.val = ((bVec S w a).val : FlockLevel3.GF128))
    (hk0 : 1 ≤ sch.k0) (hL : 2 ≤ sch.levels.size) (hr : ∀ i < sch.levels.size - 1, ¬ Verifier.remaining sch i < 4)
    (hr' : ∀ i, i + 1 < sch.levels.size - 1 → ¬ Verifier.remaining sch i - 4 + 1 < 4)
    (hopens : Opens st.merkle sch (Prover.fitted st.merkle sch salt))
    (hM0 : ∀ coins, merkleCheck st.merkle cm.cap (Verifier.lvl sch 0).cap (Verifier.lvl sch 0).d
      (positions (Verifier.lvl sch 0) coins)
      (Prover.openings st.merkle cm ((Verifier.lvl sch 0).d - (Verifier.lvl sch 0).cap)
        (Verifier.queryCount (Verifier.lvl sch 0)) (positions (Verifier.lvl sch 0) coins)).rows
      (Prover.openings st.merkle cm ((Verifier.lvl sch 0).d - (Verifier.lvl sch 0).cap)
        (Verifier.queryCount (Verifier.lvl sch 0)) (positions (Verifier.lvl sch 0) coins)).siblings
      (Prover.openings st.merkle cm ((Verifier.lvl sch 0).d - (Verifier.lvl sch 0).cap)
        (Verifier.queryCount (Verifier.lvl sch 0)) (positions (Verifier.lvl sch 0) coins)).salts
      (2 ^ (Verifier.lvl sch 0).lanes + Zk.EXTRA_LANES) = .ok ())
    {s : Talk C} {zp : Zk.ZkProof} {t : Transcript} {c' : C} (hs : s.1 = Transcript.init #[] dom)
    (h : Verity.Local.go (FlockComplete.repPZk ch (Hashes.ofSha512 Sha512.hash) st sch mk.tPad mk.rep dom tr g cm extras
      pads (Prover.padsCommitted pads salt₀) mk.extra mk.lanePad salt nonce prior words) s = .ok ((zp, t), c'))
    (hco : ∀ red u c₀, Verity.Local.go (Prover.reduce ch (Prover.behind mk.lay mk.h) (maskedReducing st)
        (some (Prover.padsCommitted pads salt₀).root) (Prover.flat cm.cap) tr) s = .ok ((red, u), c₀) →
      (∀ k < red.zc.rRest.size, red.zc.rRest[k]! ≠ 1) ∧
      ∀ c ∈ Prover.claimsOf (maskedReducing st) red extras, dot (wOf c) (Prover.switchVec tr c) = c.value)
    (hshape : (zp.level0.ybar.size == pad && decide (r < Zk.EXTRA_LANES / 2)) = true)
    (hyr : zp.proof.ligerito.finalProof.yr.size = 2 ^ (Verifier.remaining sch (sch.levels.size - 2) - 4 + 1))
    (hfin : Settles Verifier.masked st (sch, pad) r extras zp s.1 t) :
    Mirrors (repRun Verifier.masked st (sch, pad) r extras zp) s.1 () t := by
  rw [FlockArgument.Prover.repPZk_eq ch st sch named hL mk dom tr g cm extras pads _ hlay hh salt nonce prior words]
    at h
  exact masked_repetition_mirror ch st sch _ mk _ dom pads salt₀ tr g cm prior extras pad r hlay hh hp hpad hn hn' hm hk
    hab S hc hfd hmS w hpin hz ha hb hk0 hL hr hr' hopens hM0 hs h hco hshape hyr hfin

end Deployed

end FlockArgument.Direct
