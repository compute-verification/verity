module

public import security.Proofs.Training.Export
public import evidence.Proofs.Training.Shared
public import security.Proofs.Accounting.Capacity

/-! The learner is fixed across the experiment. Its actual circuit may vary.
    Only the exported answer and the information needed to explain it cross
    this boundary. Theorems take protocol guarantees as hypotheses. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Learning
open Accounting
variable {Op : Nat → Type} {d : Nat} {E : Trial d → Prop}
  {eval : ∀ {k}, Op k → Bits k → Bool} {y : Trial d → Bits d}

/-- Given the store, the answer has one comparison circuit across all
    covered datasets. Each ordinary input may depend on either half of
    the labels. The remaining supplied values have a joint bit budget. -/
def reconstructible (eval : ∀ {k}, Op k → Bits k → Bool)
    (E : Trial d → Prop) (y : Trial d → Bits d) (g b : Nat) : Prop :=
  ∀ s : Store.Data, let F := fun x => E (s,x)
    ∃ (I J : Type) (raw : Data d → I → Bool) (useful : Data d → J → Bool),
      separate F raw ∧ possibilities F useful (2^b) ∧
      (fun x => Sum.elim (raw x) (useful x)) ⟶[eval, F, g] (fun x => y (s,x))

/-- Registration bounds the prior choices for each fixed store. Policy
    bounds what the declared values can vary over once that prior is fixed.
    SPOT bounds the loss due to incorrect blocks M. The task argument requires
    uniform recovery of the export across the family as a separate premise.
    A selector for different comparison circuits cannot be chosen for free. -/
theorem from_work {I J R Block : Type} {u h r k n : Nat}
    (raw : Trial d → I → Bool) (useful : Trial d → J → Bool) (prior : Trial d → R)
    (M : Trial d → Block → Prop) (score : (Block → Prop) → Nat)
    (inputs : ∀ s, separate (fun x => E (s,x)) (fun x => raw (s,x)))
    (registration : ∀ s, possibilities (fun x => E (s,x)) (fun x => prior (s,x)) (2^r))
    (policy : ∀ s a, possibilities (fun x => E (s,x) ∧ prior (s,x) = a)
      (fun x => useful (s,x)) (2^(k*n)))
    (spot : ∀ w, E w → score (M w) ≤ h)
    (recoverOutput : ∀ s, (∀ x, E (s,x) → score (M (s,x)) ≤ h) →
      (fun x => Sum.elim (raw (s,x)) (useful (s,x))) ⟶[eval, (fun x => E (s,x)), (u+h)] (fun x => y (s,x))) :
    reconstructible eval E y (u+h) (r+k*n) := by
  intro s
  refine ⟨I,J,fun x => raw (s,x),fun x => useful (s,x),inputs s,?_,
    recoverOutput s (fun x => spot (s,x))⟩
  rw [Nat.pow_add]
  exact (registration s).by_choice (fun a _ => policy s a)

/-- A single observation has to serve the store and the predictor.
    A corrections suffice to recover the store. The predictor may be
    given the whole store. It may be nonlinear. -/
def commonRecord (E : Trial d → Prop) (f : Trial d → Bits d → Bool) (N A : Nat) : Prop :=
  ∃ (R Z : Type) (seen : Trial d → R) (correction : Trial d → Z),
    possibilities E seen N ∧ possibilities E correction A ∧
    ∀ u v, E u → E v → seen u = seen v →
      (correction u = correction v → u.1 = v.1) ∧ (u.1 = v.1 → f u = f v)

/-- The network bounds histories. Include any relevant storage, control
    and bypasses in other. PoUS and PoUB each determine a fact about the
    same store from the same information. Count what they leave ambiguous
    together, even if they overlap. No additive memory charge is assumed. -/
theorem from_communication {T H S B Z : Type} {N K A : Nat} {f : Trial d → Bits d → Bool}
    (traffic : Trial d → T) (other : Trial d → H)
    (reads : Store.Data → S) (receipt : Store.Data → B) (correction : Trial d → Z)
    (network : possibilities E traffic N) (localInputs : possibilities E other K)
    (pous : ∀ u v, E u → E v → traffic u = traffic v → other u = other v → reads u.1 = reads v.1)
    (poub : ∀ u v, E u → E v → traffic u = traffic v → other u = other v → receipt u.1 = receipt v.1)
    (ambiguity : possibilities E correction A)
    (restore : ∀ u v, E u → E v → reads u.1 = reads v.1 → receipt u.1 = receipt v.1 →
      correction u = correction v → u.1 = v.1)
    (exported : ∀ u v, E u → E v → traffic u = traffic v → other u = other v →
      u.1 = v.1 → f u = f v) : commonRecord E f (N*K) A := by
  refine ⟨T × H,Z,fun w => (traffic w,other w),correction,network.pair localInputs,ambiguity,?_⟩
  intro u v hu hv eq
  obtain ⟨wire,rest⟩ := Prod.mk.inj eq
  exact ⟨restore u v hu hv (pous u v hu hv wire rest) (poub u v hu hv wire rest),
    exported u v hu hv wire rest⟩

/-- The compute argument needs the d-bit weights exported by the deadline. -/
theorem reconstructible.bound {g b : Nat} (h : reconstructible eval E y g b) :
    hits (trials d) (fun w => E w ∧ learned w.2 (predict (y w))) ≤
      2^64 * (2^d * 2^((d+g+b)/2)) := by
  apply across_stores
  intro s
  obtain ⟨_,_,_,_,split,cap,small⟩ := h s
  exact work cap small split id

theorem commonRecord.bound {N A : Nat} {f : Trial d → Bits d → Bool}
    (h : commonRecord E f N A) :
    hits (trials d) (fun w => E w ∧ learned w.2 (f w)) ≤ (N*A)*2^d := by
  obtain ⟨_,_,seen,correction,cap,ambiguity,same⟩ := h
  let good := fun w => E w ∧ learned w.2 (f w)
  apply ((cap.pair ambiguity).pair (bits E (fun w => w.2.1))).restrict
    (D := good) (fun _ h => h.1) |>.count _ (trial_unique d)
  intro u v hu hv eq
  obtain ⟨both,left⟩ := Prod.mk.inj eq
  obtain ⟨obs,rest⟩ := Prod.mk.inj both
  obtain ⟨store,model⟩ := same u v hu.1 hv.1 obs
  have s := store rest
  have ok := hu.2
  rw [model s] at ok
  exact Prod.ext s (recover (left := true) left (identifies ok hv.2))

end Verity.Learning
