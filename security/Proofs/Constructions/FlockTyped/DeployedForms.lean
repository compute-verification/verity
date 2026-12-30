import Proofs.Constructions.FlockTyped.PadsLaw
import Proofs.Constructions.FlockTyped.DeployedOpeningRounds
import Proofs.Flock.Soundness.Discharge.ZkExec.VerdictInner

/-! The deployed masked verifier's forms in the pads (`Flock.Zk.Lin`) as the typed ones (`Affine`): `FormIs` is kept by
every operation the deployed verifier applies to a form, and by its pairs over K (`Form2Is`); `RowsAre` reads its
constraints as the typed rows; and its layout of the pads is the typed slots' (`layoutOf`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open FlockSoundness.Discharge.ZkExec (combo_size combo_c combo_a set_get repl_get map_get!)
open FlockSoundness.Refine (fOf fOf_injective)
open _root_.Flock (F128 F256)
open _root_.Flock.Zk (Lin Lin2 PadLayout)

/-- **A deployed form is a typed one**: the same constant and the same k coefficients. -/
structure FormIs {k : ℕ} (x : Lin) (a : Affine F128 k) : Prop where
  const : x.c = a.const
  size : x.a.size = k
  coeff : ∀ i : Fin k, x.a[i.val]! = a.coeff i

/-- **The deployed constraints are the typed rows**: each is zero where its row's sides are equal. -/
def RowsAre {k : ℕ} (cons : Array (String × Lin)) (rows : List (Equation (Affine F128 k))) : Prop :=
  List.Forall₂ (fun c e => FormIs c.2 (e.1 + e.2)) cons.toList rows

theorem RowsAre.append {k : ℕ} {c d : Array (String × Lin)} {l m : List (Equation (Affine F128 k))} (a : RowsAre c l)
    (b : RowsAre d m) : RowsAre (c ++ d) (l ++ m) := by
  unfold RowsAre
  rw [Array.toList_append]
  exact List.rel_append a b

/-! ## The operations -/
section forms
variable {k : ℕ} {x y : Lin} {a b : Affine F128 k}

/-- An array that reads as f, with entry j set, reads as f with j's value replaced. -/
theorem reads_set {n : ℕ} {a : Array F128} {f : Fin n → F128} (h : a.size = n ∧ ∀ i : Fin n, a[i.val]! = f i)
    (j : Fin n) (v : F128) :
    (a.set! j.val v).size = n ∧ ∀ i : Fin n, (a.set! j.val v)[i.val]! = if i = j then v else f i := by
  refine ⟨by rw [Array.set!_eq_setIfInBounds, Array.size_setIfInBounds, h.1], fun i => ?_⟩
  rw [set_get a v (by rw [h.1]; exact j.isLt) (by rw [h.1]; exact i.isLt), h.2]
  simp only [Fin.ext_iff]

theorem reads_zero (k : ℕ) : (Array.replicate k (0 : F128)).size = k ∧
    ∀ i : Fin k, (Array.replicate k (0 : F128))[i.val]! = 0 := ⟨by simp, fun i => repl_get _ i.isLt⟩

theorem FormIs.konst (c : F128) : FormIs (Lin.konst c k) (Affine.clear c : Affine F128 k) :=
  ⟨rfl, (reads_zero k).1, (reads_zero k).2⟩

/-- A number read behind its pad. -/
theorem FormIs.masked (v : F128) (j : Fin k) : FormIs (Lin.masked v j.val k) (Affine.received v j) :=
  have r := reads_set (reads_zero k) j 1
  ⟨rfl, r.1, r.2⟩

theorem FormIs.add (hx : FormIs x a) (hy : FormIs y b) : FormIs (x.add y) (a + b) := by
  refine ⟨congrArg₂ (· + ·) hx.const hy.const, by simp [Lin.add, hx.size, hy.size], fun i => ?_⟩
  unfold Lin.add
  dsimp only
  rw [FlockLevel3.getElem!_range_map _ _ _ (by simp [hx.size, hy.size]), hx.coeff, hy.coeff]
  rfl

theorem FormIs.scale (hx : FormIs x a) (e : F128) : FormIs (x.scale e) (a * e) := by
  refine ⟨congrArg (· * e) hx.const, by simp [Lin.scale, hx.size], fun i => ?_⟩
  unfold Lin.scale
  rw [map_get! _ _ (by simp [hx.size]), hx.coeff]
  rfl

theorem FormIs.addConst (hx : FormIs x a) (e : F128) : FormIs (x.addConst e) (a + e) :=
  ⟨congrArg (· + e) hx.const, hx.size, hx.coeff⟩

/-- **The product's form** at pads ja, jb and jab: a'·b' + a'·h_b + b'·h_a + h_ab. -/
theorem FormIs.product (claim : Affine F128 k) (v w : F128) (ja jb jab : Fin k) (ab : ja ≠ jb) (aab : ja ≠ jab)
    (bab : jb ≠ jab) :
    FormIs ⟨v * w, (((Array.replicate k 0).set! jb.val v).set! ja.val w).set! jab.val 1⟩
      (Product.row jab ⟨claim, .received v ja, .received w jb⟩).2 := by
  have r := reads_set (reads_set (reads_set (reads_zero k) jb v) ja w) jab 1
  refine ⟨rfl, r.1, fun i => (r.2 i).trans ?_⟩
  change _ = v * (if i = jb then 1 else 0) + w * (if i = ja then 1 else 0) + (if i = jab then 1 else 0)
  by_cases h₁ : i = jab
  · subst h₁; simp [aab.symm, bab.symm]
  by_cases h₂ : i = ja
  · subst h₂; simp [ab, aab]
  simp [h₁, h₂]

/-- **A deployed combination** of n forms is the typed sum of the scaled forms, part by part. -/
theorem FormIs.combo {n : ℕ} {ws : Array F128} {ls : Array Lin} (hw : ws.size = n) (hl : ls.size = n)
    {f : Fin n → Affine F128 k} (forms : ∀ i : Fin n, FormIs ls[i.val]! (f i)) :
    FormIs (Lin.combo ws ls k)
      ⟨∑ i : Fin n, (f i).const * ws[i.val]!, fun j => ∑ i : Fin n, (f i).coeff j * ws[i.val]!⟩ := by
  refine ⟨fOf_injective ?_, combo_size _ _ _, fun j => fOf_injective ?_⟩
  · rw [combo_c ws ls k n hw hl]
    refine Eq.trans ?_ (map_sum read (fun i => (f i).const * ws[i.val]!) Finset.univ).symm
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [map_mul, mul_comm, (forms i).const]
    rfl
  · rw [combo_a ws ls k n hw hl (fun i hi => (forms ⟨i, hi⟩).size) j.val j.isLt]
    refine Eq.trans ?_ (map_sum read (fun i => (f i).coeff j * ws[i.val]!) Finset.univ).symm
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [map_mul, mul_comm, (forms i).coeff]
    rfl

/-- What a part of a form that respects + and scaling is on a sum of scaled forms. -/
theorem part_foldr {F ι : Type} [Field F] (part : Affine F k → F) (zero : part 0 = 0)
    (add : ∀ a b, part (a + b) = part a + part b) (mul : ∀ a (g : F), part (a * g) = part a * g) (u : ι → Affine F k)
    (v : ι → F) : ∀ l : List ι,
    part (l.foldr (fun s acc => u s * v s + acc) 0) = (l.map fun s => part (u s) * v s).sum
  | [] => zero
  | s :: l => by rw [List.foldr_cons, add, mul, part_foldr part zero add mul u v l, List.map_cons, List.sum_cons]

/-- **A deployed combination of 64 forms is the typed row's `dot`.** -/
theorem FormIs.dot {ws : Array F128} {ls : Array Lin} (hw : ws.size = 64) (hl : ls.size = 64)
    {u : Fin 64 → Affine F128 k} {v : ℕ → F128} (weights : ∀ i : Fin 64, ws[i.val]! = v i.val)
    (forms : ∀ i : Fin 64, FormIs ls[i.val]! (u i)) :
    FormIs (Lin.combo ws ls k) (Constructions.FlockTyped.dot u v) := by
  have c := FormIs.combo (k := k) hw hl forms
  refine ⟨c.const.trans ?_, c.size, fun j => (c.coeff j).trans ?_⟩
  · refine Eq.trans ?_ (part_foldr (fun a : Affine F128 k => a.const) rfl (fun _ _ => rfl) (fun _ _ => rfl) u
      (fun s : Fin 64 => v s.val) (List.finRange 64)).symm
    dsimp only
    rw [← Fin.sum_univ_def]
    exact Finset.sum_congr rfl fun i _ => by rw [weights]
  · have e := part_foldr (fun a : Affine F128 k => a.coeff j) rfl (fun _ _ => rfl) (fun _ _ => rfl) u
      (fun s : Fin 64 => v s.val) (List.finRange 64)
    rw [← Fin.sum_univ_def] at e
    dsimp only at e ⊢
    unfold Constructions.FlockTyped.dot
    rw [e]
    exact Finset.sum_congr rfl fun i _ => by rw [weights]

end forms

/-! ## Forms over K -/
section pairs
variable {k : ℕ} {x y : Lin2} {a b : Wide (Affine F128 k)}

/-- A deployed form over K is a typed one, word by word. -/
def Form2Is (x : Lin2) (a : Wide (Affine F128 k)) : Prop := FormIs x.1 a.c0 ∧ FormIs x.2 a.c1

theorem Form2Is.konst (v : F256) :
    Form2Is (_root_.Flock.Zk.l2konst v k) (⟨.clear v.c0, .clear v.c1⟩ : Wide (Affine F128 k)) :=
  ⟨.konst _, .konst _⟩

theorem Form2Is.masked (v : F256) (i j : Fin k) :
    Form2Is (_root_.Flock.Zk.l2masked v i.val j.val k) ⟨.received v.c0 i, .received v.c1 j⟩ :=
  ⟨.masked _ _, .masked _ _⟩

theorem Form2Is.add (hx : Form2Is x a) (hy : Form2Is y b) : Form2Is (_root_.Flock.Zk.l2add x y) (a + b) :=
  ⟨hx.1.add hy.1, hx.2.add hy.2⟩

/-- The deployed product by a number r of K, on one pair of parts p, q. -/
theorem scale_parts (p q : F128) (r : Wide F128) :
    p * r.c0 + q * (wide r * F256.u).c0 = p * r.c0 + q * r.c1 * F256.xinv ∧
      p * r.c1 + q * (wide r * F256.u).c1 = (p + q) * (r.c0 + r.c1) + p * r.c0 := by
  have two : (2 : F128) = 0 := CharP.cast_eq_zero F128 2
  constructor
  · change p * r.c0 + q * (r.c0 * 0 + F256.xinv * (r.c1 * 1)) = _
    ring
  · change p * r.c1 + q * ((r.c0 + r.c1) * (0 + 1) + r.c0 * 0) = _
    linear_combination (-(p * r.c0)) * two

/-- **A form over K times a public number of K.** -/
theorem Form2Is.scale (hx : Form2Is x a) (r : Wide F128) : Form2Is (_root_.Flock.Zk.l2scale x (wide r)) (a * r) := by
  have h₀ := (hx.1.scale r.c0).add (hx.2.scale (wide r * F256.u).c0)
  have h₁ := (hx.1.scale r.c1).add (hx.2.scale (wide r * F256.u).c1)
  exact ⟨⟨h₀.const.trans (scale_parts _ _ r).1, h₀.size, fun i => (h₀.coeff i).trans (scale_parts _ _ r).1⟩,
    ⟨h₁.const.trans (scale_parts _ _ r).2, h₁.size, fun i => (h₁.coeff i).trans (scale_parts _ _ r).2⟩⟩

end pairs

/-! ## The layout -/

/-- The deployed layout of S's pads. -/
def layoutOf (S : Constraints) : PadLayout := .new S.m S.kLog (firstLanes S.m)

/-- Both sides of a layout fact as numbers. -/
local macro "place" : tactic => `(tactic| (simp only [layoutOf, PadLayout.new, PadLayout.len, PadLayout.tw,
  PadLayout.ty, PadLayout.tx, PadLayout.hab, PadLayout.lgE, PadLayout.lgMsg, PadLayout.lgOod, PadLayout.zp,
  PadLayout.lc, PadLayout.fc, PadLayout.fb, PadLayout.fa, PadLayout.ml, PadLayout.r1c, PadLayout.r1ab, padCount, Slot.index,
  Fin.val_zero, Fin.val_one] <;> omega))

section layout
variable (S : Constraints)

/-- The layout has the typed count of pads. -/
theorem layoutOf_len : (layoutOf S).len = padCount S := by place

theorem layout_rowAB (i : Fin 64) : (layoutOf S).r1ab i.val = (Slot.rowAB i : Slot S).index.val := by place
theorem layout_rowC (i : Fin 64) : (layoutOf S).r1c i.val = (Slot.rowC i : Slot S).index.val := by place
theorem layout_round (j : Fin (S.m - 6)) (t : Fin 2) :
    (layoutOf S).ml j.val t.val = (Slot.round j t : Slot S).index.val := by place
theorem layout_a : (layoutOf S).fa = (Slot.a : Slot S).index.val := by place
theorem layout_b : (layoutOf S).fb = (Slot.b : Slot S).index.val := by place
theorem layout_c : (layoutOf S).fc = (Slot.c : Slot S).index.val := by place
theorem layout_lincheckRound (j : Fin (S.kLog - 6)) (t : Fin 2) :
    (layoutOf S).lc j.val t.val = (Slot.lincheckRound j t : Slot S).index.val := by place
theorem layout_row (i : Fin 64) : (layoutOf S).zp i.val = (Slot.row i : Slot S).index.val := by place
theorem layout_value : (layoutOf S).lgOod 0 = (Slot.value : Slot S).index.val := by place
theorem layout_lane (j : Fin (firstLanes S.m)) (t : Fin 4) :
    (layoutOf S).lgMsg j.val t.val = (Slot.lane j t : Slot S).index.val := by place
theorem layout_hiding (i t : Fin 2) : (layoutOf S).lgE i.val t.val = (Slot.hiding i t : Slot S).index.val := by place
theorem layout_product : (layoutOf S).hab = (Slot.product : Slot S).index.val := by place
theorem layout_x : (layoutOf S).tx = (Slot.x : Slot S).index.val := by place
theorem layout_y : (layoutOf S).ty = (Slot.y : Slot S).index.val := by place
theorem layout_w : (layoutOf S).tw = (Slot.w : Slot S).index.val := by place

/-- The deployed masked schedule's level-0 lanes are the typed count, on a statement that is not wide-leaf. -/
theorem zkSchedule_lanes {m : ℕ} (low : 25 ≤ m) (high : m ≤ 35) {sch : _root_.Flock.Schedule} {tPad : ℕ}
    (h : _root_.Flock.Zk.schedule false m = .ok (sch, tPad)) : sch.k0 = firstLanes m := by
  have key : ∀ m : Fin 36, 25 ≤ m.val → (match _root_.Flock.Zk.schedule false m.val with
      | .ok v => decide (v.1.k0 = firstLanes m.val)
      | .error _ => true) = true := by decide +kernel
  have := key ⟨m, by omega⟩ low
  simpa only [h, decide_eq_true_eq] using this

end layout

end Constructions.FlockTyped.Deployed
