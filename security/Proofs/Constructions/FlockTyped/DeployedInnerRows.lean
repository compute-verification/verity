import Proofs.Constructions.FlockTyped.InnerLaw
import Proofs.Constructions.FlockTyped.DeployedOpeningResidual
import Proofs.Flock.Soundness.Discharge.ZkExec.VerdictInner

/-! The deployed inner check's rows against the typed ones: the pads' layout and the triple's rows (`layoutOf_len`,
`triple_deployed`), the batched row (`batchRows_deployed`), and its coefficients against Y (`padDot_deployed`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open FlockSoundness.Refine
open FlockSoundness.Discharge.ZkExec (combo_size combo_c combo_a set_get repl_get)
open _root_.Flock (F128)

section Local
variable {S : Constraints}
structure FormIs (x : _root_.Flock.Zk.Lin) (a : Affine F128 (padCount S)) : Prop where
  const : x.c = a.const
  size : x.a.size = padCount S
  coeff : ∀ i, x.a[i.val]! = a.coeff i
def RowsAre (cons : Array (String × _root_.Flock.Zk.Lin)) (rows : List (Equation (Affine F128 (padCount S)))) : Prop :=
  List.Forall₂ (fun c e => FormIs c.2 (e.1 + e.2)) cons.toList rows
end Local

/-- The deployed layout of S's pads. -/
def layoutOf (S : Constraints) : _root_.Flock.Zk.PadLayout := .new S.m S.kLog (firstLanes S.m)

theorem layoutOf_len (S : Constraints) : (layoutOf S).len = padCount S := by
  simp only [layoutOf, _root_.Flock.Zk.PadLayout.new, _root_.Flock.Zk.PadLayout.len, _root_.Flock.Zk.PadLayout.tw,
    _root_.Flock.Zk.PadLayout.hab, _root_.Flock.Zk.PadLayout.zp, _root_.Flock.Zk.PadLayout.lc,
    _root_.Flock.Zk.PadLayout.fc, _root_.Flock.Zk.PadLayout.fa, padCount]
  omega

/-- The pads' code has 2^`innerDepth` columns. -/
theorem innerDepth_pow (k : ℕ) : (k + innerPadding).nextPowerOfTwo * 2 ^ 3 = 2 ^ innerDepth k := by
  obtain ⟨j, hj⟩ := Nat.isPowerOfTwo_nextPowerOfTwo (k + innerPadding)
  rw [innerDepth, hj, Nat.log2_two_pow, pow_add]

section rows
variable {S : Constraints}

/-- A form's coefficients against Y, on both sides. -/
theorem padDot_deployed {x : _root_.Flock.Zk.Lin} {a : Affine F128 (padCount S)} (h : FormIs x a) (y : Array F128) :
    padDot a.coeff y.toList = _root_.Flock.dot x.a y := by
  refine read.injective ?_
  rw [show read (_root_.Flock.dot x.a y) = fOf (_root_.Flock.dot x.a y) from rfl, fOf_dot _ _ _ h.size, padDot_sum,
    map_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [map_mul, ← h.coeff, toList_getD]
  rfl

/-- What a part of a form that respects + and scaling is on the batched row. -/
theorem batchRows_part {F : Type} [Field F] {k : ℕ} (part : Affine F k → F)
    (add : ∀ a b, part (a + b) = part a + part b) (mul : ∀ a (g : F), part (a * g) = part a * g) :
    ∀ (rows : List (Equation (Affine F k))) (γ : List F) (acc : Affine F k), γ.length = rows.length →
    part ((rows.zip γ).foldl (fun acc (e, g) => acc + (e.1 + e.2) * g) acc) =
      part acc + ∑ i : Fin rows.length, part (rows[i].1 + rows[i].2) * γ.getD i 0
  | [], _, _, _ => by simp
  | e :: rows, g :: γ, acc, h => by
    rw [List.zip_cons_cons, List.foldl_cons, batchRows_part part add mul rows γ _ (by simpa using h), add, mul,
      add_assoc]
    exact congrArg _ (Fin.sum_univ_succ fun i : Fin (rows.length + 1) =>
      part ((e :: rows)[i].1 + (e :: rows)[i].2) * (g :: γ).getD i 0).symm

/-- **The deployed batched row is the typed one.** -/
theorem batchRows_deployed {cons : Array (String × _root_.Flock.Zk.Lin)}
    {rs : List (Equation (Affine F128 (padCount S)))}
    (rows : RowsAre cons rs) (γ : Array F128) (size : γ.size = rs.length) :
    FormIs (_root_.Flock.Zk.Lin.combo γ (cons.map (·.2)) (padCount S)) (batchRows rs γ.toList) := by
  have count : cons.size = rs.length := by simpa using rows.length_eq
  have row : ∀ i : Fin rs.length, FormIs (cons.map (·.2))[i.val]! (rs[i].1 + rs[i].2) := fun i => by
    have hi : i.val < cons.size := by rw [count]; exact i.isLt
    rw [getElem!_pos _ _ (by simpa using hi), Array.getElem_map]
    exact rows.get (by simpa using hi) i.isLt
  refine ⟨fOf_injective ?_, combo_size _ _ _, fun i => fOf_injective ?_⟩
  · rw [combo_c γ _ _ rs.length size (by simpa using count)]
    refine Eq.trans ?_ (congrArg read ((batchRows_part (fun a => a.const) (fun _ _ => rfl) (fun _ _ => rfl) rs
      γ.toList 0 (by simpa using size)).trans (zero_add _)).symm)
    rw [map_sum]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [map_mul, mul_comm, toList_getD, (row j).const]
    rfl
  · rw [combo_a γ _ _ rs.length size (by simpa using count) (fun j hj => (row ⟨j, hj⟩).size) i.val i.isLt]
    refine Eq.trans ?_ (congrArg read ((batchRows_part (fun a => a.coeff i) (fun _ _ => rfl) (fun _ _ => rfl) rs
      γ.toList 0 (by simpa using size)).trans (zero_add _)).symm)
    rw [map_sum]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [map_mul, mul_comm, toList_getD, (row j).coeff]
    rfl

/-- An array that reads as f, with entry j set, reads as f with j's value replaced. -/
theorem reads_set {n : ℕ} {a : Array F128} {f : Fin n → F128}
    (h : a.size = n ∧ ∀ i : Fin n, a[i.val]! = f i) (j : Fin n) (v : F128) :
    (a.set! j.val v).size = n ∧ ∀ i : Fin n, (a.set! j.val v)[i.val]! = if i = j then v else f i := by
  refine ⟨by rw [Array.set!_eq_setIfInBounds, Array.size_setIfInBounds, h.1], fun i => ?_⟩
  rw [set_get a v (by rw [h.1]; exact j.isLt) (by rw [h.1]; exact i.isLt), h.2]
  simp only [Fin.ext_iff]

/-- The deployed layout's places of the triple's pads are the typed slots'. -/
theorem layoutOf_slots (S : Constraints) :
    (layoutOf S).fa = (Slot.a : Slot S).index.val ∧ (layoutOf S).fb = (Slot.b : Slot S).index.val ∧
      (layoutOf S).hab = (Slot.product : Slot S).index.val ∧ (layoutOf S).tx = (Slot.x : Slot S).index.val ∧
      (layoutOf S).ty = (Slot.y : Slot S).index.val ∧ (layoutOf S).tw = (Slot.w : Slot S).index.val := by
  simp only [layoutOf, _root_.Flock.Zk.PadLayout.new, _root_.Flock.Zk.PadLayout.tw, _root_.Flock.Zk.PadLayout.tx,
    _root_.Flock.Zk.PadLayout.ty, _root_.Flock.Zk.PadLayout.fb, _root_.Flock.Zk.PadLayout.hab,
    _root_.Flock.Zk.PadLayout.zp, _root_.Flock.Zk.PadLayout.lc, _root_.Flock.Zk.PadLayout.fc,
    _root_.Flock.Zk.PadLayout.fa, Slot.index]
  refine ⟨trivial, ?_, ?_, ?_, ?_, ?_⟩ <;> omega

/-- The triple's forms' constants, and their coefficients at pad i. -/
theorem tripleRows_forms {E : Type} [Add E] [Mul E] [Zero E] [OfNat E 1] (ε ρ σ : E) (i : Fin (padCount S)) :
    let at_ := fun s : Slot S => if i = s.index then (1 : E) else 0
    ((tripleRows (S := S) ε ρ σ).map fun e => (e.1 + e.2).const) =
        [0 * ε + 0 + ρ, 0 + 0 + σ, 0 * ε + 0 + 0 * σ + 0 * ρ + ρ * σ] ∧
      ((tripleRows (S := S) ε ρ σ).map fun e => (e.1 + e.2).coeff i) =
        [at_ .a * ε + at_ .x + 0, at_ .b + at_ .y + 0, at_ .product * ε + at_ .w + at_ .x * σ + at_ .y * ρ + 0] :=
  ⟨rfl, rfl⟩

/-- **The deployed triple is the typed one's rows.** -/
theorem triple_deployed (ε ρ σ : F128) :
    RowsAre (_root_.Flock.Zk.triple (layoutOf S) ε ρ σ) (tripleRows (S := S) ε ρ σ) := by
  obtain ⟨ha, hb, hab, hx, hy, hw⟩ := layoutOf_slots S
  have zero : (Array.replicate (padCount S) (0 : F128)).size = padCount S ∧
      ∀ i : Fin (padCount S), (Array.replicate (padCount S) (0 : F128))[i.val]! = 0 :=
    ⟨by simp, fun i => repl_get _ i.isLt⟩
  have inj : ∀ s s' : Slot S, s.index = s'.index ↔ s = s' := fun s s' => Slot.index_injective.eq_iff
  have forms := tripleRows_forms (S := S) ε ρ σ
  have consts := (forms (Slot.a : Slot S).index).1
  unfold _root_.Flock.Zk.triple
  dsimp only
  rw [layoutOf_len, ha, hb, hab, hx, hy, hw]
  unfold tripleRows at forms consts ⊢
  simp only [List.map_cons, List.map_nil, List.cons.injEq, and_true] at forms consts
  have r₀ := reads_set (reads_set zero (Slot.a : Slot S).index ε) (Slot.x : Slot S).index 1
  have r₁ := reads_set (reads_set zero (Slot.b : Slot S).index 1) (Slot.y : Slot S).index 1
  have r₂ := reads_set (reads_set (reads_set (reads_set zero (Slot.product : Slot S).index ε) (Slot.w : Slot S).index 1)
    (Slot.x : Slot S).index σ) (Slot.y : Slot S).index ρ
  refine .cons ⟨?_, ?_, fun i => ?_⟩ (.cons ⟨?_, ?_, fun i => ?_⟩ (.cons ⟨?_, ?_, fun i => ?_⟩ .nil)) <;> dsimp only
  · rw [consts.1]; simp
  · exact r₀.1
  · rw [r₀.2, (forms i).2.1]
    by_cases h₁ : i = (Slot.a : Slot S).index
    · subst h₁; simp [inj]
    · simp [h₁]
  · rw [consts.2.1]; simp
  · exact r₁.1
  · rw [r₁.2, (forms i).2.2.1]
    by_cases h₁ : i = (Slot.b : Slot S).index
    · subst h₁; simp [inj]
    · simp [h₁]
  · rw [consts.2.2]; simp
  · exact r₂.1
  · rw [r₂.2, (forms i).2.2.2]
    by_cases h₁ : i = (Slot.product : Slot S).index
    · subst h₁; simp [inj]
    by_cases h₂ : i = (Slot.w : Slot S).index
    · subst h₂; simp [inj]
    by_cases h₃ : i = (Slot.x : Slot S).index
    · subst h₃; simp [inj]
    simp [h₁, h₂, h₃]

end rows

end Constructions.FlockTyped.Deployed
