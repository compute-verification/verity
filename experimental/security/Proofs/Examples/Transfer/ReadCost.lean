module

public import security.Proofs.Examples.Transfer.EdgeProducts
public import security.Proofs.Transfer.Cost

/-! A logical read at a fixed address per challenge bit.
This example measures NAND gates only. -/
@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer.Read
open Verity Program
open EdgeProducts (Draw Ports X)
open FullHash (nand raw)
variable {m n : Nat} (addr : Fin n → Fin m)

def declared (w : Draw (Fin n) m) (i : Fin n) := nand (w.1 (addr i)) (w.2 i)

-- Repeated addresses still give different functions of the challenge.
theorem sources {C : CircuitDescription BitOp} {feed : C.Gate → Ports (Fin n) m}
    {pin : Fin n → C.Gate} (ok : ∀ w, trace C feed X w ∘ pin = declared addr w) :
    n ≤ (used C pin).length := by
  have nd := List.nodup_finRange n
  suffices (List.finRange n).length ≤ (used C pin).length by simpa using this
  refine count_sources (C:=C) (feed:=feed) (pin:=pin) (X:=X) (T:=declared addr)
    (E:=fun _ => True) (F:=fun _ => True) (fun w _ => ok w)
    (fun _ _ => trivial) _ nd ?_ ?_
  · intro i _ j _ same
    apply Classical.byContradiction
    intro ne
    have := same (fun _ => true, fun k => decide (i = k)) trivial
    simp [declared,nand,ne] at this
  · rintro i _ ((j|b)|j) same
    · have := same (fun _ => false,fun _ => false) trivial
      contradiction
    · have h := same (fun _ => false,fun _ => false) trivial
      have k := same (fun _ => true,fun _ => true) trivial
      cases b <;> contradiction
    · have := same (fun _ => false,fun _ => false) trivial
      contradiction

theorem exact : MinSize X (declared addr) n := by
  constructor
  · have h := FullHash.select (FullHash.parallel (@X (Fin n) m)
      (fun i => Sum.inl (Sum.inl (addr i))) Sum.inr) Sum.inl
    rw [show FullHash.width (Fin n) = n from List.length_finRange] at h
    exact h
  · rintro a ⟨C,l,feed,p,ok⟩
    exact Nat.le_trans (sources addr (C:=C) (feed:=feed) (pin:=p) (fun w => ok w trivial))
      (Nat.le_trans (List.length_filter_le _ _) l)

/-- A target depending only on the payload costs its full standalone
minimum. Set every challenge bit to zero after removing the answer gates. -/
theorem independent {Y : Type} (g : Bits m → Y → Bool) {G : Nat}
    (hg : MinSize (@X (Fin n) m) (g ∘ Prod.fst) G) :
    MinSize X (Complexity.joint (declared addr) (g ∘ Prod.fst)) (n+G) := by
  refine ⟨Complexity.together BitOp.eval _ (exact addr).fits hg.fits,?_⟩
  rintro a ⟨C,l,feed,p,ok⟩
  have first (w) : trace C feed X w ∘ (p ∘ Sum.inl) = declared addr w :=
    congrArg (· ∘ Sum.inl) (ok w trivial)
  have paid := sources addr (C:=C) (feed:=feed) (pin:=p ∘ Sum.inl) first
  obtain ⟨D,sz,f,r,same⟩ := splice C feed (p ∘ Sum.inl) X (declared addr)
    (fun _ => True) (fun w _ => first w) (p ∘ Sum.inr)
  let pick : Ports (Fin n) m ⊕ Fin n → Ports (Fin n) m :=
    Sum.elim (Sum.elim Sum.inl (fun _ => .inl (.inr false))) (fun _ => .inl (.inr true))
  have residual : Size (@X (Fin n) m) (g ∘ Prod.fst) D.computedGates.length := by
    refine ⟨D,Nat.le_refl _,pick ∘ f,r,?_⟩
    intro w _
    let z : Draw (Fin n) m := (w.1,fun _ => false)
    have eq : X w ∘ pick = Sum.elim (X z) (declared addr z) := by
      funext i
      rcases i with ((i|i)|i) <;> simp [pick,z,X,raw,declared,nand]
    change D.evaluate BitOp.eval ((X w ∘ pick) ∘ f) ∘ r = _
    rw [eq]
    exact (same z trivial).trans (congrArg (· ∘ Sum.inr) (ok z trivial))
  have := hg.least _ residual
  have : (used C (p ∘ Sum.inl)).length ≤ C.computedGates.length := List.length_filter_le _ _
  omega

theorem shared : MinSize X (Complexity.joint (declared addr) (declared addr)) n := by
  have h := exact addr
  refine ⟨h.fits.of_projection id (fun _ _ => rfl),?_⟩
  rintro a ⟨C,l,feed,p,ok⟩
  exact h.least _ ⟨C,l,feed,p ∘ Sum.inl,fun w hw => congrArg (· ∘ Sum.inl) (ok w hw)⟩

/-- One concrete payload-only target for independent sharing tests. -/
theorem negate_cost (i : Fin m) :
    MinSize (@X (Fin n) m) ((fun x : Bits m => fun _ : Fin 1 => !(x i)) ∘ Prod.fst) 1 := by
  constructor
  · let a : Fin 1 → Ports (Fin n) m := fun _ => .inl (.inl i)
    have h := FullHash.select (FullHash.parallel (@X (Fin n) m) a a) Sum.inl
    rw [show FullHash.width (Fin 1) = 1 from List.length_finRange] at h
    obtain ⟨C,l,feed,p,ok⟩ := h
    refine ⟨C,l,feed,p,fun w hw => (ok w hw).trans ?_⟩
    funext j
    change nand (w.1 i) (w.1 i) = !(w.1 i)
    cases w.1 i <;> rfl
  · rintro b ⟨C,l,feed,p,ok⟩
    have le : (used C p).length ≤ b := Nat.le_trans (List.length_filter_le _ _) l
    refine Nat.le_trans ?_ le
    refine count_sources (C:=C) (feed:=feed) (pin:=p) (X:=X)
      (T:=((fun x : Bits m => fun _ : Fin 1 => !(x i)) ∘ Prod.fst))
      (E:=fun _ => True) (F:=fun _ => True) ok (fun _ _ => trivial)
      [0] (by decide) (fun j _ k _ _ => by omega) ?_
    intro _ _ port same
    have h := same (fun _ => false,fun _ => false) trivial
    have k := same (fun _ => true,fun _ => true) trivial
    rcases port with ((j|b)|j)
    · contradiction
    · cases b <;> contradiction
    · contradiction

/-- The same declared function realizes both extremes of shareability. -/
theorem endpoints {Y : Type} (g : Bits m → Y → Bool) {G : Nat}
    (hg : MinSize (@X (Fin n) m) (g ∘ Prod.fst) G) (pos : 0 < G) (reads : 0 < n) :
    MinSize X (declared addr) n ∧ relativeCost n n = 1 ∧
    MinSize X (Complexity.joint (declared addr) (g ∘ Prod.fst)) (n+G) ∧
    shareability n G (n+G) = 0 ∧
    MinSize X (Complexity.joint (declared addr) (declared addr)) n ∧
    shareability n n n = 1 := by
  have unit (a : Nat) (h : 0 < a) : (a : Rat) / a = 1 := by
    have p := Rat.natCast_pos.mpr h
    have := Rat.lt_div_iff (a:=(1:Rat)) (b:=(a:Rat)) p
    have := Rat.div_lt_iff (c:=(1:Rat)) (a:=(a:Rat)) p
    grind
  refine ⟨exact addr,unit _ reads,independent addr g hg,?_,shared addr,?_⟩
  · unfold shareability marginal
    rw [Nat.add_sub_cancel_left,unit _ pos]
    grind
  · unfold shareability marginal
    rw [Nat.sub_self]
    simp [Rat.div_def]
    grind

end Verity.Transfer.Read
