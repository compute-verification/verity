module

public import security.Proofs.Transfer.Projection
public import security.Proofs.Transfer.Replay

/-! Only the selected parent of a high product can be unknown after the
effective mask is fixed. The list on which we need concentration is
chosen before this mask. The task input distribution is unrestricted. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer.Parents
open Verity Program InputComplexity Classical
variable {I J A D S H Z : Type} {C : CircuitDescription BitOp}
  {seeds : List S} {xs : List A} {data : A → D → Bool} {budget : Cost}
  {s q g K limit α β δ den err scale : Nat}

/-- The same wires must agree on the probe family F and the event E.
    The exceptional seeds depend on the circuit and readout, never on x. -/
theorem Probes.masked_transfer {X : S × A → I → Bool} {T : S → J → Bool}
    {E F : S × A → Prop} {feed : C.Gate → I}
    (tests : Probes X (fun w => T w.1) F)
    (m : Matches (fun w => F w ∨ E w) (trace C feed X)
      (fun w => T w.1) (fun _ => True) (fun _ => True))
    (js : List J) (nd : js.Nodup) (all : ∀ j, j ∈ js)
    (cap : C.computedGates.length ≤ 2*js.length+s)
    (simple : ∀ u, Low budget.cLoc budget.kLoc data
      (fun x => Sum.elim (X (u,x)) (id : Bool → Bool)) g K)
    (tail : ∀ front : List J, front.Nodup → front.length ≤ 3*s+q →
      den * hits seeds (fun u => limit < (front.filter (T u)).length) ≤ β * seeds.length)
    (hc : 1 ≤ budget.cLoc) (hk : 2 ≤ budget.kLoc)
    (work : g+(s+limit) ≤ budget.cTot) (bits : K+2*(s+limit) ≤ budget.kTot)
    (read : Fin q → C.Gate) :
    ∃ bad : S → Prop, den * hits seeds bad ≤ β * seeds.length ∧
      ∀ u, ¬bad u → Reproducible data budget (fun x => E (u,x))
        (fun x => trace C feed X (u,x) ∘ read) := by
  obtain ⟨pin,same⟩ := pins (C := C) (feed := feed) (X := X) m
  have matchF w (hw : F w) := same w (.inl hw)
  have ok w (hw : E w) := same w (.inr hw)
  obtain ⟨a⟩ := allocate (C := C) (pin := pin) (feed := feed) tests.toTests matchF
  obtain ⟨front,uniq,bound,covers⟩ := a.frontier tests matchF js nd all cap read
  refine ⟨_,tail front uniq bound,?_⟩
  intro u small
  let keep := front.filter (T u)
  have size : keep.length ≤ limit := Nat.le_of_not_gt small
  obtain ⟨Y,r,sz,cost,same⟩ := a.answer js nd cap hc hk read
    (fun x => (u,x)) (fun x => E (u,x)) (simple u) keep (fun p h => by
      rcases h with raw|⟨i,rfl⟩|⟨i,rfl,needed,gone⟩
      · exact ⟨.inl (feed p),fun x _ =>
          (C.evaluate_input BitOp.eval (X (u,x) ∘ feed) p raw).symm⟩
      · exact ⟨.inr (T u i),fun x hx => (congrFun (ok (u,x) hx) i).symm⟩
      · have zero : T u i = false :=
          Bool.eq_false_iff.mpr (fun on => gone (List.mem_filter.mpr ⟨covers _ needed,on⟩))
        refine ⟨.inr true,?_⟩
        intro x hx
        have h := (a.gate i (u,x)).symm.trans ((congrFun (ok _ hx) i).trans zero)
        symm
        exact (show trace C feed X (u,x) (a.parent i) = true ∧ _ by simpa using h).1)
  exact ⟨Y,⟨_,_,by omega,by omega,cost⟩,same⟩

/-- All bounds are in the original experiment. The probe set can be
chosen after fixing the circuit, before varying the prefix or task input.
The event E records successful matches and may be larger than the probe set. -/
theorem by_masked_projection {hs : List H} {accept : S × A → H → Prop} {view : S × A → H → Z}
    {E : Z → S × A → Prop} {Q : A → (Fin q → Bool) → Prop}
    (X : Z → S × A → I → Bool) (T : Z → S → J → Bool)
    (feed : Z → C.Gate → I) (read : Z → Fin q → C.Gate)
    (independent : IndependentView hs view)
    (error : AcceptedOutside (pairs seeds xs) hs accept view E err scale)
    (ban : Task.Hard xs (Within data · budget) Q δ den)
    (js : List J) (nd : js.Nodup) (all : ∀ j, j ∈ js)
    (cap : C.computedGates.length ≤ 2*js.length+s)
    (probes : ∀ z, den * hits (pairs seeds xs) (E z) ≤ α * (pairs seeds xs).length ∨
      ∃ F, Probes (X z) (fun w => T z w.1) F ∧
        Matches (fun w => F w ∨ E z w) (trace C (feed z) (X z))
          (fun w => T z w.1) (fun _ => True) (fun _ => True))
    (simple : ∀ z u, Low budget.cLoc budget.kLoc data
      (fun x => Sum.elim (X z (u,x)) (id : Bool → Bool)) g K)
    (tail : ∀ z (front : List J), front.Nodup → front.length ≤ 3*s+q →
      den * hits seeds (fun u => limit < (front.filter (T z u)).length) ≤ β * seeds.length)
    (hc : 1 ≤ budget.cLoc) (hk : 2 ≤ budget.kLoc)
    (work : g+(s+limit) ≤ budget.cTot) (bits : K+2*(s+limit) ≤ budget.kTot) :
    Task.Joint (pairs (pairs seeds xs) hs) (fun p => p.1.2) (fun p => accept p.1 p.2)
      (fun p => let z := view p.1 p.2
                trace C (feed z) (X z) p.1 ∘ read z)
      Q (max α (δ+β)*scale + err*den) (den*scale) := by
  apply by_replay (α := α) (β := β)
    (τ := fun z w => trace C (feed z) (X z) w ∘ read z)
    (fun _ => id) independent error ban
  intro z
  rcases probes z with small|⟨F,tests,m⟩
  · exact .inl small
  exact .inr (tests.masked_transfer (feed := feed z) (T := T z) (E := E z)
    m js nd all cap (simple z) (tail z) hc hk work bits (read z))

end Verity.Transfer.Parents
