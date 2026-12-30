module

public import security.Definitions.Transfer
public import security.Proofs.Communication
public import security.Proofs.Transfer.Finite

/-! Reuse one draw and one input layout when composing information bounds. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer
open Verity Program InputComplexity
variable {W A D I J : Type} {ws : List W} {xs : List A} {task : W → A}
  {data : A → D → Bool} {b b' : Cost} {E F : W → Prop}
  {U : W → I → Bool} {V : W → J → Bool} {c k g K B : Nat}

theorem Low.reproducible {Y : A → J → Bool} (low : Low c k data Y g K) (event : A → Prop) :
    Reproducible data ⟨c,k,g,K⟩ event Y :=
  ⟨Y,⟨g,K,Nat.le_refl _,Nat.le_refl _,low⟩,fun _ _ => rfl⟩

theorem Reproducible.select {e : A → Prop} {Y : A → I → Bool}
    (h : Reproducible data b e Y) (read : J → I) :
    Reproducible data b e (fun x => Y x ∘ read) := by
  obtain ⟨Y',⟨g',K',work,bits,low⟩,ok⟩ := h
  exact ⟨_,⟨g',K',work,bits,low.select read⟩,fun x hx => congrArg (· ∘ read) (ok x hx)⟩

theorem Reproducible.everywhere {Y : A → J → Bool}
    (h : Reproducible data b (fun _ => True) Y) : Within data Y b := by
  obtain ⟨Y',cheap,ok⟩ := h
  exact (show Y' = Y from funext fun x => ok x trivial) ▸ cheap

/-- A deterministic implementation uses one seed and keeps the input unchanged. -/
theorem InformationalSimplicity.of_low {Y : A → J → Bool} (pos : 0 < xs.length)
    (low : Low c k data Y g K) :
    InformationalSimplicity xs id xs data ⟨c,k,g,K⟩ (fun _ => True) Y := by
  refine ⟨Unit,[()],fun _ x => x,by simpa using pos,?_,fun _ => ⟨fun _ => rfl,low.reproducible _⟩⟩
  intro test
  rw [count_rows]
  simp

/-- Changing the output preserves the original law, including any correlations
    with the task input. The comparison circuit may depend on the seed. -/
theorem InformationalSimplicity.map (simple : InformationalSimplicity ws task xs data b E U)
    (step : ∀ draw : A → W, Reproducible data b (E ∘ draw) (U ∘ draw) →
      Reproducible data b' (F ∘ draw) (V ∘ draw)) :
    InformationalSimplicity ws task xs data b' F V := by
  obtain ⟨S,seeds,draw,pos,law,each⟩ := simple
  exact ⟨S,seeds,draw,pos,law,fun s => ⟨(each s).1,step _ (each s).2⟩⟩

theorem InformationalSimplicity.select (simple : InformationalSimplicity ws task xs data b E U)
    (read : J → I) :
    InformationalSimplicity ws task xs data b E (fun w => U w ∘ read) :=
  simple.map fun _ h => h.select read

/-- On F, first reproduce U and then evaluate a fixed recovery circuit.
    Each additional NAND uses at most two incoming wires. -/
theorem InformationalSimplicity.recover
    (simple : InformationalSimplicity ws task xs data ⟨b.cLoc,b.kLoc,g,K⟩ E U)
    (sub : ∀ w, F w → E w) (run : U ⟶[BitOp.eval,F,B] V)
    (hc : 1 ≤ b.cLoc) (hk : 2 ≤ b.kLoc) (work : g+B ≤ b.cTot) (bits : K+2*B ≤ b.kTot) :
    InformationalSimplicity ws task xs data b F V := by
  obtain ⟨R,size,f,o,eq⟩ := run
  apply simple.map
  rintro draw ⟨Y,⟨a,r,wa,kr,low⟩,same⟩
  let answer := fun x => R.evaluate BitOp.eval (Y x ∘ f) ∘ o
  have tail : Y ⟶[BitOp.eval,fun _ => True,B] answer := ⟨R,size,f,o,fun _ _ => rfl⟩
  refine ⟨answer,⟨a+B,r+2*B,Nat.le_trans (Nat.add_le_add_right wa _) work,
    Nat.le_trans (Nat.add_le_add_right kr _) bits,low.seq (Low.of_gates hc hk tail)⟩,?_⟩
  intro x hx
  unfold answer
  rw [same x (sub _ hx)]
  exact eq _ hx

end Verity.Transfer
