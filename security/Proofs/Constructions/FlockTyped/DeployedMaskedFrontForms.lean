import Proofs.Constructions.FlockTyped.DeployedSessionConverse
import Proofs.Constructions.FlockTyped.MaskedFrontLaw
import Proofs.Flock.Soundness.Discharge.ZkExec.VerdictInner
import Proofs.Flock.Soundness.Discharge.ZkExec.PlaysRep
import Proofs.Flock.Soundness.Discharge.Composed.Inner.ZerocheckReplay
import Proofs.Flock.Soundness.Discharge.Composed.Inner.LincheckReplay

/-! The deployed masked front against the typed one: the two statements (`FrontRun`, `FrontRuns`), and the deployed
forms (`Flock.Zk.Lin`) as the typed forms in the pads (`FormIs`), through each operation the deployed replay applies. -/
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open FlockSoundness FlockSoundness.Refine
open FlockSoundness.Discharge.ZkExec (combo_size combo_c combo_a set_get repl_get)
open _root_.Flock (F128 Stmt Setup Round Switched Transcript Zk.Lin)
open _root_.Flock.RecAlgebra (Fits)
open _root_.Flock

/-! ## The contract -/

/-- The deployed layout of S's pads. -/
def layoutOf (S : Constraints) : Zk.PadLayout := .new S.m S.kLog (firstLanes S.m)

/-- A deployed form is this typed form: the same constant, and coefficient i its coefficient i. -/
structure FormIs {k : ℕ} (x : Zk.Lin) (a : Affine F128 k) : Prop where
  const : x.c = a.const
  size : x.a.size = k
  coeff : ∀ i : Fin k, x.a[i.val]! = a.coeff i

/-- The deployed rows, each a form that must vanish, are the typed equations, in order. -/
def RowsAre {k : ℕ} (cons : Array (String × Zk.Lin)) (rows : List (Equation (Affine F128 k))) : Prop :=
  List.Forall₂ (fun c e => FormIs c.2 (e.1 + e.2)) cons.toList rows

/-- The typed masked front on a deployed proof's numbers and a record's coins. -/
def frontAt (S : Constraints) (points : Array (Array F128)) (p : Flock.Proof) (o : HiddenResponse ByteArray F128 F128)
    (oc : OpeningCoins F128) (R : Array Round) :=
  maskedFront lagrange skip pinned packing S (link S (linkPoints S points))
    (⟨zerocheckResponse S p.zerocheck, lincheckResponse S p.lincheck, ringSwitchResponse S p.ringSwitches, o⟩ :
      MaskedMessages ByteArray F128 F128 S) p.zerocheck.finalC (repetitionCoins S R oc)

/-- The deployed masked front: the replay, then the ring switch on the two masked claims' own checks. -/
def frontProg (st : Setup) (lay : Zk.PadLayout) (p : Flock.Proof) (root : ByteArray) (extras : Array Flock.Claim) :
    Transcript.TM (Zk.Replayed × F128 × Array Switched) := do
  let rp ← Zk.replay st lay p root
  let ab := rp.claims[0]!
  let c := rp.claims[1]!
  let (T, sws) ← Flock.ringSwitch st.m
    (#[{ ab with value := Zk.claimCheck ab p.ringSwitches[0]! },
      { c with value := Zk.claimCheck c p.ringSwitches[1]! }] ++ extras) p.ringSwitches
  pure (rp, T, sws)

/-- The rows the deployed front owes the inner argument. -/
def frontRows (rp : Zk.Replayed) (p : Flock.Proof) : Array (String × Zk.Lin) :=
  rp.cons ++ #[("ring switch ab", rp.abValue.addConst (Zk.claimCheck rp.claims[0]! p.ringSwitches[0]!)),
    ("ring switch c", rp.cValue.addConst (Zk.claimCheck rp.claims[1]! p.ringSwitches[1]!))]

section contract
variable (st : Stmt) (h : StmtWF st) (wf : RegionsWF st)

/-- An accepting deployed masked front, read by the typed one. -/
def FrontRun : Prop := ∀ (p : Flock.Proof) (root P : ByteArray) (rs : Array Round) (points : Array (Array F128))
  (extras : Array Flock.Claim) (o : HiddenResponse ByteArray F128 F128) (oc : OpeningCoins F128)
  (rp : Zk.Replayed) (T : F128) (sws : Array Switched) (t' : Transcript),
  let S := constraintsOf st h wf
  14 ≤ st.m → RoundsWF rs → points.size = 2 → (∀ q ∈ points.toList, q.size = st.mPts) →
  st.extraClaims points = .ok extras →
  frontProg (Setup.ofCircuit st) (layoutOf S) p root extras ⟨rs, 0, P⟩ = .ok ((rp, T, sws), t') →
    let f := frontAt S points p o oc rs
    Hold f.2.1 ∧ RowsAre (frontRows rp p) f.2.2 ∧ T = (rsAt S p points rs).1.total ∧
      sws = switched S (claimsOf (claimsAt S p points rs)) rs (switchStart S) ∧
      (∀ k < S.claims, (rs[switchStart S + k]!).coins.size = 7) ∧ t'.rounds = rs ∧ t'.k = switchStart S + S.claims + 1

/-- The typed masked front's clear equations make the deployed one run. -/
def FrontRuns : Prop := ∀ (p : Flock.Proof) (root : ByteArray) (points : Array (Array F128))
  (extras : Array Flock.Claim) (κ : Array (Array F128)) (o : HiddenResponse ByteArray F128 F128) (oc : OpeningCoins F128),
  let S := constraintsOf st h wf
  14 ≤ st.m → (∀ r ∈ st.c.ranges.toList, FlockComplete.JsonRT.SlotOk st.c r) → points.size = 2 →
  (∀ q ∈ points.toList, q.size = st.mPts) → st.extraClaims points = .ok extras →
  PhaseCoins st.m st.c.kLog S.claims κ 0 → p.ringSwitches.size = S.claims →
  (∀ k < S.claims, (p.ringSwitches[k]!).size = 128) → Hold (frontAt S points p o oc (Converse.roundsOf κ)).2.1 →
    ∀ P : ByteArray, ∃ F : ℕ → ByteArray, ∀ rs, Fits κ F rs 0 (switchStart S + S.claims + 1) → RoundsWF rs →
      ∃ out, frontProg (Setup.ofCircuit st) (layoutOf S) p root extras ⟨rs, 0, P⟩ =
        .ok (out, ⟨rs, switchStart S + S.claims + 1, ByteArray.empty⟩)

end contract

/-! ## The deployed forms, operation by operation -/
section forms
variable {k : ℕ} {x y : Zk.Lin} {a b : Affine F128 k}

theorem FormIs.add (hx : FormIs x a) (hy : FormIs y b) : FormIs (x.add y) (a + b) := by
  refine ⟨congrArg₂ (· + ·) hx.const hy.const, by simp [Zk.Lin.add, hx.size, hy.size], fun i => ?_⟩
  have hi : i.val < min x.a.size y.a.size := by rw [hx.size, hy.size, min_self]; exact i.isLt
  refine (FlockLevel3.getElem!_range_map _ _ i.val hi).trans ?_
  rw [hx.coeff, hy.coeff]; rfl

theorem FormIs.scale (hx : FormIs x a) (g : F128) : FormIs (x.scale g) (a * g) := by
  refine ⟨congrArg (· * g) hx.const, by simp [Zk.Lin.scale, hx.size], fun i => ?_⟩
  refine (FlockSoundness.Discharge.ZkExec.map_get! x.a (· * g) (by rw [hx.size]; exact i.isLt)).trans ?_
  rw [hx.coeff]; rfl

theorem FormIs.addConst (hx : FormIs x a) (g : F128) : FormIs (x.addConst g) (a + g) :=
  ⟨congrArg (· + g) hx.const, hx.size, hx.coeff⟩

theorem FormIs.masked (v : F128) (j : Fin k) : FormIs (.masked v j.val k) (.received v j) := by
  refine ⟨rfl, by simp [Zk.Lin.masked], fun i => ?_⟩
  refine (set_get _ _ (by simp) (by simp)).trans ?_
  rw [repl_get k i.isLt]
  simp only [Affine.received, Fin.ext_iff]

/-- Equal forms, on the typed side. -/
theorem FormIs.of_eq (hx : FormIs x a) (e : a = b) : FormIs x b := e ▸ hx

theorem affine_ext {a b : Affine F128 k} (h₀ : a.const = b.const) (h : ∀ i, a.coeff i = b.coeff i) : a = b := by
  obtain ⟨c, u⟩ := a
  obtain ⟨d, v⟩ := b
  obtain rfl : c = d := h₀
  obtain rfl : u = v := funext h
  rfl

theorem affine_add_comm (a b : Affine F128 k) : a + b = b + a :=
  affine_ext (add_comm a.const b.const) fun i => add_comm (a.coeff i) (b.coeff i)

/-- A part of a form that respects + and scaling, on a row of 64 forms against 64 numbers. -/
theorem dot_part (part : Affine F128 k → F128) (zero : part 0 = 0) (add : ∀ a b, part (a + b) = part a + part b)
    (mul : ∀ a g, part (a * g) = part a * g) (u : Fin 64 → Affine F128 k) (v : ℕ → F128) :
    part (dot u v) = ∑ s : Fin 64, part (u s) * v s.val := by
  unfold dot
  rw [← foldr_finRange]
  induction List.finRange 64 with
  | nil => exact zero
  | cons s l ih => rw [List.foldr_cons, List.foldr_cons, add, mul, ih]

/-- The deployed combination of 64 forms is the typed row of them. -/
theorem FormIs.combo {ws : Array F128} {ls : Array Zk.Lin} {u : Fin 64 → Affine F128 k} {v : ℕ → F128}
    (hw : ws.size = 64) (hl : ls.size = 64) (hv : ∀ s : Fin 64, ws[s.val]! = v s.val)
    (hu : ∀ s : Fin 64, FormIs ls[s.val]! (u s)) : FormIs (.combo ws ls k) (dot u v) := by
  refine ⟨fOf_injective ?_, combo_size _ _ _, fun i => fOf_injective ?_⟩
  · rw [combo_c ws ls k 64 hw hl, dot_part (·.const) rfl (fun _ _ => rfl) (fun _ _ => rfl),
      show fOf (∑ s : Fin 64, (u s).const * v s.val) = read (∑ s : Fin 64, (u s).const * v s.val) from rfl, map_sum]
    refine Finset.sum_congr rfl fun s _ => ?_
    rw [map_mul, mul_comm, (hu s).const, hv]; rfl
  · rw [combo_a ws ls k 64 hw hl (fun j hj => (hu ⟨j, hj⟩).size) i.val i.isLt,
      dot_part (·.coeff i) rfl (fun _ _ => rfl) (fun _ _ => rfl),
      show fOf (∑ s : Fin 64, (u s).coeff i * v s.val) = read (∑ s : Fin 64, (u s).coeff i * v s.val) from rfl, map_sum]
    refine Finset.sum_congr rfl fun s _ => ?_
    rw [map_mul, mul_comm, (hu s).coeff, hv]; rfl

end forms

end Constructions.FlockTyped.Deployed
