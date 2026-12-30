import Proofs.Constructions.FlockTyped.DeployedMaskedFrontSwitch
import Proofs.Constructions.FlockTyped.DeployedMaskedFrontContract
import Proofs.Constructions.FlockTyped.DeployedMaskedFrontLincheck
import Proofs.Flock.Soundness.Discharge.Composed.Inner.ZerocheckReplay
import Proofs.Flock.Soundness.Discharge.Composed.Inner.LincheckReplay
import Proofs.Flock.Soundness.Discharge.ZkExec.PlaysRep

/-! The deployed masked front's pieces as typed forms: the layout's places are the typed slots (`layoutOf_index`), the
replay's running forms and rows are the typed checks' on the read response (`running_form`, `product_form`,
`lincheckRunning_form`, `row_form`), where an accepting replay leaves the record (`replay_shape`), and a ring-switch row
(`switch_row`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open FlockSoundness FlockSoundness.Refine
open FlockSoundness.Discharge.ZkExec (set_get repl_get replay_cons_size)
open FlockSoundness.Discharge.Composed
open _root_.Flock (F128 Stmt Setup Round Switched Transcript Zk.Lin)
open _root_.Flock

variable {S : Constraints}

/-! ## The masked phases' forms -/

/-- Equal forms, on the typed side. -/
theorem FormIs.of_eq {k : ℕ} {x : Zk.Lin} {a b : Affine F128 k} (hx : FormIs x a) (e : a = b) : FormIs x b := e ▸ hx

/-- The deployed layout's places are the typed slots'. -/
theorem layoutOf_index (S : Constraints) :
    (layoutOf S).len = padCount S ∧ (layoutOf S).fa = (Slot.a : Slot S).index.val ∧
      (layoutOf S).fb = (Slot.b : Slot S).index.val ∧ (layoutOf S).fc = (Slot.c : Slot S).index.val ∧
      (layoutOf S).hab = (Slot.product : Slot S).index.val ∧
      (∀ j t, (layoutOf S).ml j.val t.val = (Slot.round (S := S) j t).index.val) ∧
      (∀ j t, (layoutOf S).lc j.val t.val = (Slot.lincheckRound (S := S) j t).index.val) ∧
      ∀ i, (layoutOf S).zp i.val = (Slot.row (S := S) i).index.val := by
  refine ⟨?_, rfl, ?_, ?_, ?_, fun j t => rfl, fun j t => ?_, fun i => ?_⟩ <;>
    simp only [layoutOf, Zk.PadLayout.new, Zk.PadLayout.len, Zk.PadLayout.tw, Zk.PadLayout.hab, Zk.PadLayout.zp,
      Zk.PadLayout.lc, Zk.PadLayout.fc, Zk.PadLayout.fb, Zk.PadLayout.fa, padCount, Slot.index] <;>
    omega

/-- A number received at the slot the deployed layout names. -/
theorem received_form (v : F128) (s : Slot S) {n : ℕ} (e : n = s.index.val) :
    FormIs (.masked v n (layoutOf S).len) (Affine.received v s.index) := by
  rw [(layoutOf_index S).1, e]; exact .masked v s.index

/-- The deployed proof as the masked messages, its opening given. -/
abbrev frontMessages (S : Constraints) (p : Flock.Proof) (o : HiddenResponse ByteArray F128 F128) :
    MaskedMessages ByteArray F128 F128 S :=
  ⟨zerocheckResponse S p.zerocheck, lincheckResponse S p.lincheck, ringSwitchResponse S p.ringSwitches, o⟩

/-- The zerocheck's check on the forms a deployed proof is read as. -/
def zcForms (S : Constraints) (p : Flock.Proof) (o : HiddenResponse ByteArray F128 F128) (R : Array Round) :=
  checkZerocheck skip pinned S (FlockTyped.read (frontMessages S p o)).zerocheck (zerocheckCoins S R 0)

/-- The lincheck's, from the zerocheck's. -/
def lcForms (S : Constraints) (p : Flock.Proof) (o : HiddenResponse ByteArray F128 F128) (R : Array Round) :=
  checkLincheck lagrange S (zcForms S p o R).1 (FlockTyped.read (frontMessages S p o)).lincheck
    (lincheckCoins S R (0 + 3 + (S.m - 6)))

section numbers
variable (p : Flock.Proof) (o : HiddenResponse ByteArray F128 F128) (R : Array Round)

theorem computedC_form : FormIs (ZerocheckMasked.computedC (layoutOf S) p.zerocheck ((R[0 + 2]!).coins.getD 0 0))
    (rowDot (skip.other (zerocheckCoins S R 0).z) (FlockTyped.read (frontMessages S p o)).zerocheck.rowC) := by
  unfold ZerocheckMasked.computedC
  rw [(layoutOf_index S).1]
  refine FormIs.dot (by rw [lagrange_size, nodesL_size]) (by simp [ZerocheckMasked.r1c]) (fun s => ?_) fun s => ?_
  · rw [dite_eq_left s.isLt]; rfl
  · rw [ZerocheckMasked.r1c, ZerocheckMasked.get_map_lin _ s.isLt]
    exact received_form _ (.rowC s) rfl

theorem running0_form : FormIs (ZerocheckMasked.running0 (layoutOf S) p.zerocheck ((R[0 + 2]!).coins.getD 0 0))
    (skipRound rowDot (skip.vanishing (zerocheckCoins S R 0).z) (skip.other (zerocheckCoins S R 0).z)
      (FlockTyped.read (frontMessages S p o)).zerocheck.rowAB (FlockTyped.read (frontMessages S p o)).zerocheck.rowC) := by
  refine FormIs.add ?_ (computedC_form p o R)
  rw [(layoutOf_index S).1]
  refine FormIs.dot (combWeights_size _) (by simp) (fun s => ?_) fun s => ?_
  · rw [dite_eq_left s.isLt]; rfl
  · rw [ZerocheckMasked.get_map_lin _ s.isLt, ZerocheckMasked.r1c, ZerocheckMasked.r1ab,
      ZerocheckMasked.get_map_lin _ s.isLt, ZerocheckMasked.get_map_lin _ s.isLt]
    exact (received_form _ (.rowAB s) rfl).add (received_form _ (.rowC s) rfl)

/-- The deployed zerocheck's running form ends at the typed product's claim. -/
theorem running_form (r rho : Array F128)
    (hr : ∀ i : Fin (S.m - 6), r[i.val]! = outerPoint pinned (zerocheckCoins S R 0).outer i)
    (hρ : ∀ i : Fin (S.m - 6), rho[i.val]! = (zerocheckCoins S R 0).ρ i) :
    FormIs (ZerocheckMasked.running (layoutOf S) p.zerocheck r rho ((R[0 + 2]!).coins.getD 0 0) (S.m - 6))
      (zerocheckRounds (outerPoint pinned (zerocheckCoins S R 0).outer) (skipRound rowDot
        (skip.vanishing (zerocheckCoins S R 0).z) (skip.other (zerocheckCoins S R 0).z)
        (FlockTyped.read (frontMessages S p o)).zerocheck.rowAB (FlockTyped.read (frontMessages S p o)).zerocheck.rowC)
        (FlockTyped.read (frontMessages S p o)).zerocheck.rounds (zerocheckCoins S R 0).ρ) := by
  have go : ∀ n ≤ S.m - 6, FormIs (ZerocheckMasked.running (layoutOf S) p.zerocheck r rho
      ((R[0 + 2]!).coins.getD 0 0) n) (claims (fun i => zerocheckRound (outerPoint pinned (zerocheckCoins S R 0).outer i))
        (FlockTyped.read (frontMessages S p o)).zerocheck.rounds (zerocheckCoins S R 0).ρ (skipRound rowDot
          (skip.vanishing (zerocheckCoins S R 0).z) (skip.other (zerocheckCoins S R 0).z)
          (FlockTyped.read (frontMessages S p o)).zerocheck.rowAB (FlockTyped.read (frontMessages S p o)).zerocheck.rowC) n) := by
    intro n
    induction n with
    | zero => intro _; exact running0_form p o R
    | succ n ih =>
      intro hn
      rw [claims_succ _ _ _ _ (show n < S.m - 6 by omega)]
      have i₁ := received_form (p.zerocheck.rounds[n]!).1 (.round (S := S) ⟨n, hn⟩ 0) ((layoutOf_index S).2.2.2.2.2.1 ⟨n, hn⟩ 0)
      have i₂ := received_form (p.zerocheck.rounds[n]!).2 (.round (S := S) ⟨n, hn⟩ 1) ((layoutOf_index S).2.2.2.2.2.1 ⟨n, hn⟩ 1)
      have e₁ := hr ⟨n, hn⟩
      have e₂ := hρ ⟨n, hn⟩
      dsimp only at e₁ e₂
      rw [ZerocheckMasked.running, ZerocheckMasked.roundL, e₁, e₂]
      exact (((((ih (by omega)).add (i₁.scale _)).scale _).scale _).add (i₁.scale _)).add (i₂.scale _)
  exact (go _ le_rfl).of_eq (claims_all _ _ _ _)

/-- The deployed product a·b is the typed product row's right side. -/
theorem product_form (claim : Affine F128 (padCount S)) : FormIs (ZerocheckMasked.prodL (layoutOf S) p.zerocheck)
    (Product.row (Slot.product : Slot S).index
      ⟨claim, Affine.received p.zerocheck.finalA (Slot.a : Slot S).index,
        Affine.received p.zerocheck.finalB (Slot.b : Slot S).index⟩).2 := by
  obtain ⟨len, ha, hb, -, hab, -⟩ := layoutOf_index S
  unfold ZerocheckMasked.prodL
  rw [len, ha, hb, hab]
  refine ⟨rfl, by simp, fun i => ?_⟩
  rw [set_get _ _ (by simp) (by simp), set_get _ _ (by simp) (by simp), set_get _ _ (by simp) (by simp),
    repl_get _ i.isLt]
  have inj : ∀ s s' : Slot S, s.index = s'.index ↔ s = s' := fun s s' => Slot.index_injective.eq_iff
  change _ = p.zerocheck.finalA * (if i = (Slot.b : Slot S).index then 1 else 0) +
    p.zerocheck.finalB * (if i = (Slot.a : Slot S).index then 1 else 0) +
      if i = (Slot.product : Slot S).index then 1 else 0
  simp only [← Fin.ext_iff]
  by_cases h₁ : i = (Slot.product : Slot S).index
  · subst h₁; simp [inj]
  by_cases h₂ : i = (Slot.a : Slot S).index
  · subst h₂; simp [inj]
  by_cases h₃ : i = (Slot.b : Slot S).index
  · subst h₃; simp [inj]
  simp [h₁, h₂, h₃]

/-- The deployed lincheck's running form ends at the typed claim after its rounds. -/
theorem lincheckRunning_form (ts : Array F128)
    (hts : ∀ j : Fin (S.kLog - 6), ts[j.val]! = (lincheckCoins S R (0 + 3 + (S.m - 6))).rounds j) :
    let c := lincheckCoins S R (0 + 3 + (S.m - 6))
    let a := Affine.received p.zerocheck.finalA (Slot.a : Slot S).index
    let b := Affine.received p.zerocheck.finalB (Slot.b : Slot S).index
    FormIs (Lincheck.lcRunning (layoutOf S) p.zerocheck.finalA p.zerocheck.finalB c.α c.β p.lincheck.rounds ts
      (S.kLog - 6)) (claimAfter c.rounds (a * c.α + b + c.β) (FlockTyped.read (frontMessages S p o)).lincheck.rounds) := by
  intro c a b
  have start : FormIs ((((Zk.Lin.masked p.zerocheck.finalA (layoutOf S).fa (layoutOf S).len).scale c.α).add
      (.masked p.zerocheck.finalB (layoutOf S).fb (layoutOf S).len)).addConst c.β) (a * c.α + b + c.β) :=
    (((received_form _ .a (layoutOf_index S).2.1).scale _).add (received_form _ .b (layoutOf_index S).2.2.1)).addConst _
  have go : ∀ n ≤ S.kLog - 6, FormIs ((List.range n).foldl (Lincheck.lcStep (layoutOf S) p.lincheck.rounds ts)
      ((((Zk.Lin.masked p.zerocheck.finalA (layoutOf S).fa (layoutOf S).len).scale c.α).add
      (.masked p.zerocheck.finalB (layoutOf S).fb (layoutOf S).len)).addConst c.β)) (claims (fun _ => update)
        (FlockTyped.read (frontMessages S p o)).lincheck.rounds c.rounds (a * c.α + b + c.β) n) := by
    intro n
    induction n with
    | zero => intro _; exact start
    | succ n ih =>
      intro hn
      rw [claims_succ _ _ _ _ (show n < S.kLog - 6 by omega), List.range_succ, List.foldl_append]
      have i₁ := received_form (p.lincheck.rounds[n]!).1 (.lincheckRound (S := S) ⟨n, hn⟩ 0)
        ((layoutOf_index S).2.2.2.2.2.2.1 ⟨n, hn⟩ 0)
      have i₂ := received_form (p.lincheck.rounds[n]!).2 (.lincheckRound (S := S) ⟨n, hn⟩ 1)
        ((layoutOf_index S).2.2.2.2.2.2.1 ⟨n, hn⟩ 1)
      have e := hts ⟨n, hn⟩
      dsimp only at e
      simp only [List.foldl_cons, List.foldl_nil, Lincheck.lcStep, e]
      have e₀ := (ih (by omega)).add i₁
      exact ((i₂.scale _).add (((e₀.add i₁).add i₂).scale _)).add e₀
  exact (go _ le_rfl).of_eq (claims_all _ _ _ _)

/-- A row of the lincheck's 64 received entries. -/
theorem row_form {ws : Array F128} {v : ℕ → F128} (hw : ws.size = 64) (hv : ∀ s : Fin 64, ws[s.val]! = v s.val) :
    FormIs (.combo ws (Lincheck.lcZp (layoutOf S) p.lincheck.zPartial) (layoutOf S).len)
      (dot (FlockTyped.read (frontMessages S p o)).lincheck.row v) := by
  have forms : ∀ s : Fin 64, FormIs (Lincheck.lcZp (layoutOf S) p.lincheck.zPartial)[s.val]!
      ((FlockTyped.read (frontMessages S p o)).lincheck.row s) := fun s => by
    rw [Lincheck.lcZp, ZerocheckMasked.get_map_lin _ s.isLt]
    exact received_form _ (.row s) ((layoutOf_index S).2.2.2.2.2.2.2 s)
  rw [(layoutOf_index S).1] at *
  exact FormIs.dot hw (by simp [Lincheck.lcZp]) hv forms

end numbers

end Constructions.FlockTyped.Deployed

namespace Constructions.FlockTyped.Deployed
open FlockSoundness FlockSoundness.Refine _root_.Flock

/-- **Where an accepting replay leaves the record**: past the zerocheck's and the lincheck's rounds, its outer coins'
    round having issued m − 13. -/
theorem replay_shape (st : Setup) (lay : Zk.PadLayout) (p : Flock.Proof) (root : ByteArray) (hm : 14 ≤ st.m)
    {t t' : Transcript} {rp : Zk.Replayed} (h : Zk.replay st lay p root t = .ok (rp, t')) :
    t'.rounds = t.rounds ∧ t'.k = t.k + 3 + (st.m - 6) + 3 + (st.kLog - 6) ∧ (t.rounds[t.k + 1]!).n = st.m - 13 := by
  unfold Zk.replay at h
  dsimp only at h
  obtain ⟨t₁, k₁, h⟩ := label_bind h
  obtain ⟨t₂, k₂, h⟩ := absorbBytes_bind h
  obtain ⟨t₃, k₃, h⟩ := absorbBytes_bind h
  obtain ⟨t₄, k₄, h⟩ := label_bind h
  obtain ⟨t₅, k₅, h⟩ := label_bind h
  obtain ⟨t₆, k₆, h⟩ := absorbBytes_bind h
  obtain ⟨-, -, t₇, r₇, kk₇, h⟩ := sampleVec_bind (by decide) h
  obtain ⟨-, n₈, t₈, r₈, kk₈, h⟩ := sampleVec_bind (by omega) h
  obtain ⟨t₉, k₉, h⟩ := absorbSlice_bind h
  obtain ⟨t₁₀, k₁₀, h⟩ := absorbSlice_bind h
  obtain ⟨-, -, t₁₁, r₁₁, kk₁₁, h⟩ := sample_bind h
  obtain ⟨s, t₁₂, hloop, h⟩ := bind_ok h
  obtain ⟨t₁₃, k₁₃, h⟩ := absorbF_bind h
  obtain ⟨t₁₄, k₁₄, h⟩ := absorbF_bind h
  obtain ⟨t₁₅, k₁₅, h⟩ := label_bind h
  obtain ⟨-, -, t₁₆, r₁₆, kk₁₆, h⟩ := sample_bind h
  obtain ⟨-, -, t₁₇, r₁₇, kk₁₇, h⟩ := sample_bind h
  obtain ⟨s', t₁₈, hloop', h⟩ := bind_ok h
  rcases hf : st.fold.folded ((t₁₅.rounds[t₁₅.k]!).coins.getD 0 0) ((t₁₆.rounds[t₁₆.k]!).coins.getD 0 0)
      (_root_.Flock.skipWeights ((t₁₀.rounds[t₁₀.k]!).coins.getD 0 0)) (s.2.extract 0 (st.kLog - 6)) s'.2 with err | v
  · rw [hf] at h
    obtain ⟨_, _, h₀, _⟩ := bind_ok h
    cases h₀
  rw [hf] at h
  simp only [pure_bind] at h
  obtain ⟨-, h⟩ := check_bind h
  obtain ⟨t₁₉, k₁₉, h⟩ := absorbSlice_bind h
  obtain ⟨-, -, t₂₀, r₂₀, kk₂₀, h⟩ := sample_bind h
  obtain ⟨-, rfl⟩ := pure_ok h
  rw [forIn_range_eq] at hloop hloop'
  obtain ⟨a₁, b₁, -, -⟩ := Discharge.ZkExec.forIn_push _ (fun i x tt b tt' hb => by
      obtain ⟨tt₁, kk₁, hb⟩ := absorbF_bind hb
      obtain ⟨tt₂, kk₂, hb⟩ := absorbF_bind hb
      obtain ⟨-, nn, tt₃, rr₃, kk₃, hb⟩ := sample_bind hb
      obtain ⟨rfl, rfl⟩ := pure_ok hb
      have e1 : tt₂.rounds = tt.rounds := by rw [kk₂.2, kk₁.2]
      have e2 : tt₂.k = tt.k := by rw [kk₂.1, kk₁.1]
      refine ⟨by rw [← e1, ← e2]; exact nn, by rw [rr₃, e1], by rw [kk₃, e2], ?_⟩
      rw [← e1, ← e2]
      exact ⟨_, rfl⟩)
    (st.m - 6) 0 _ t₁₁ t₁₂ s hloop
  obtain ⟨a₂, b₂, -, -⟩ := Discharge.ZkExec.forIn_push _ (fun i x tt b tt' hb => by
      obtain ⟨tt₁, kk₁, hb⟩ := absorbF_bind hb
      obtain ⟨tt₂, kk₂, hb⟩ := absorbF_bind hb
      obtain ⟨-, nn, tt₃, rr₃, kk₃, hb⟩ := sample_bind hb
      obtain ⟨rfl, rfl⟩ := pure_ok hb
      have e1 : tt₂.rounds = tt.rounds := by rw [kk₂.2, kk₁.2]
      have e2 : tt₂.k = tt.k := by rw [kk₂.1, kk₁.1]
      refine ⟨by rw [← e1, ← e2]; exact nn, by rw [rr₃, e1], by rw [kk₃, e2], ?_⟩
      rw [← e1, ← e2]
      exact ⟨_, rfl⟩)
    (st.kLog - 6) 0 _ t₁₇ t₁₈ s' hloop'
  have hr₆ : t₆.rounds = t.rounds ∧ t₆.k = t.k :=
    ⟨by rw [k₆.2, k₅.2, k₄.2, k₃.2, k₂.2, k₁.2], by rw [k₆.1, k₅.1, k₄.1, k₃.1, k₂.1, k₁.1]⟩
  refine ⟨?_, ?_, ?_⟩
  · rw [r₂₀, k₁₉.2, a₂, r₁₇, r₁₆, k₁₅.2, k₁₄.2, k₁₃.2, a₁, r₁₁, k₁₀.2, k₉.2, r₈, r₇, hr₆.1]
  · rw [kk₂₀, k₁₉.1, b₂, kk₁₇, kk₁₆, k₁₅.1, k₁₄.1, k₁₃.1, b₁, kk₁₁, k₁₀.1, k₉.1, kk₈, kk₇, hr₆.2]
    omega
  · rw [r₇, kk₇, hr₆.1, hr₆.2] at n₈; exact n₈

end Constructions.FlockTyped.Deployed

namespace Constructions.FlockTyped.Deployed
open FlockSoundness FlockSoundness.Refine _root_.Flock

/-- A claim's value is its slices at its weights, whatever the value it carries. -/
theorem claimCheck_eq {A : Type} {S : Constraints} (hm : 7 ≤ S.m) {c : Flock.Claim} {cl : Claim F128 A S}
    (h : IsClaim S c ⟨c.value, cl.skip, cl.point⟩) (s : Array F128) :
    Zk.claimCheck c s = (List.finRange 128).foldl (fun acc v => acc + s[v.val]! * switchWeight cl v) 0 := by
  refine read.injective ?_
  rw [show Zk.claimCheck c s = _root_.Flock.dot (wOf c) s from rfl, weights_eq S hm h, finRange_foldl, zero_add, map_sum]
  simp only [map_mul]
  rfl

/-- **A ring-switch row, deployed**: a form plus a claim's check is the typed equation's left side plus that form. -/
theorem switch_row {k : ℕ} {S : Constraints} (hm : 7 ≤ S.m) {c : Flock.Claim} {cl : Claim F128 (Affine F128 k) S}
    (h : IsClaim S c ⟨c.value, cl.skip, cl.point⟩) (s : Array F128) {x : Zk.Lin} {a : Affine F128 k} (hx : FormIs x a) :
    FormIs (x.addConst (Zk.claimCheck c s)) ((switchEquation cl fun v : Fin 128 => s[v.val]!).1 + a) := by
  refine ⟨?_, hx.size, fun i => ?_⟩
  · show x.c + _ = ((0 : Affine F128 k).const + _) + a.const
    rw [hx.const, claimCheck_eq hm h, show (0 : Affine F128 k).const = 0 from rfl, zero_add, add_comm]
  · show x.a[i.val]! = (0 : Affine F128 k).coeff i + a.coeff i
    rw [hx.coeff, show (0 : Affine F128 k).coeff i = 0 from rfl, zero_add]

/-- The switched claims read the claims' points alone. -/
theorem switched_points (S : Constraints) {cs cs' : Fin S.claims → Claim F128 F128 S} (same : ∀ k, (cs k).point = (cs' k).point)
    (rs : Array Round) (k₀ : ℕ) : switched S (claimsOf cs) rs k₀ = switched S (claimsOf cs') rs k₀ := by
  unfold switched
  refine Array.map_congr_left fun i hi => ?_
  have hi : i < S.claims := by simpa using hi
  have e : ∀ cs : Fin S.claims → Claim F128 F128 S, (claimsOf cs)[i]! = claimOf (cs ⟨i, hi⟩) := fun cs => by
    rw [getElem!_pos (claimsOf cs) i (by simpa [claimsOf] using hi)]; simp [claimsOf]
  simp only [e, claimOf, same]

end Constructions.FlockTyped.Deployed
