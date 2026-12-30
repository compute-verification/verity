module

public import security.Proofs.Transfer.Bound
public import security.Proofs.Transfer.LimitedReuse
public import security.Proofs.Transfer.Structural

/-! Security corollaries of the fixed-circuit transfer theorems. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer
open Verity Program InputComplexity

variable {W H Z I J A D Y : Type} {C : CircuitDescription BitOp}
  {ws : List W} {hs : List H} {xs : List A} {X : W → I → Bool} {T : W → J → Bool}
  {task : W → A} {data : A → D → Bool} {accept : W → H → Prop}
  {view : W → H → Z} {E : Z → W → Prop} {b : Cost}
  {α δ den err scale g K q s G : Nat}

/-- A fixed circuit supplies one joint size bound per visible tape.
    The transfer proof needs only the two functions and their joint cost. -/
theorem Correspondence.by_size {Q : A → (Y → Bool) → Prop}
    {feed : Z → C.Gate → I}
    (corr : Correspondence (C := C) ws hs accept view E (fun z => trace C (feed z) X) T err scale)
    (read : Z → Y → C.Gate) (cap : C.computedGates.length ≤ G)
    (transfer : ∀ ⦃F : W → Prop⦄ ⦃g : W → Y → Bool⦄, Size X (Complexity.joint T g) G F →
      α * ws.length < den * hits ws F → DistributionalComm ws task xs data b F g)
    (ban : Task.Hard xs (Comm data · b) Q δ den) :
    Task.Joint (pairs ws hs) (fun p => task p.1) (fun p => accept p.1 p.2)
      (fun p => let z := view p.1 p.2
                trace C (feed z) X p.1 ∘ read z)
      Q (max α δ * scale + err*den) (den*scale) :=
  corr.joint read ban fun z agree =>
    transfer (joint_size cap agree (fun j _ => ⟨read z j,trivial,fun _ _ => rfl⟩))

namespace Parents

theorem by_exact_replay {Q : A → (Y → Bool) → Prop}
    (feed : Z → C.Gate → I) (read : Z → Y → C.Gate)
    (corr : Correspondence (C := C) ws hs accept view E (fun z => trace C (feed z) X) T err scale)
    (js : List J) (nd : js.Nodup)
    (tests : ∀ F, α * ws.length < den * hits ws F → Tests X T F)
    (simple : DistributionalComm ws task xs data b (fun _ => True) (both X T))
    (cap : C.computedGates.length ≤ 2*js.length)
    (hard : Task.Hard xs (Comm data · b) Q δ den) :
    Task.Joint (pairs ws hs) (fun p => task p.1) (fun p => accept p.1 p.2)
      (fun p => let z := view p.1 p.2
                trace C (feed z) X p.1 ∘ read z)
      Q (max α δ * scale + err*den) (den*scale) :=
  corr.joint read hard fun z agree large =>
    ((tests _ large).transfer (feed := feed z) agree js nd cap simple).select (read z)

theorem by_projection [Nonempty I] {Q : A → (Fin q → Bool) → Prop}
    (feed : Z → C.Gate → I) (read : Z → Fin q → C.Gate)
    (corr : Correspondence (C := C) ws hs accept view E (fun z => trace C (feed z) X) T err scale)
    (js : List J) (nd : js.Nodup) (all : ∀ j, j ∈ js)
    (tests : ∀ F, α * ws.length < den * hits ws F → Probes X T F)
    (simple : DistributionalComm ws task xs data ⟨b.cLoc,b.kLoc,g,K⟩
      (fun _ => True) (Complexity.joint X T))
    (cap : C.computedGates.length ≤ 2*js.length+s)
    (hc : 1 ≤ b.cLoc) (hk : 2 ≤ b.kLoc)
    (work : g+(4*s+q) ≤ b.cTot) (bits : K+2*(4*s+q) ≤ b.kTot)
    (hard : Task.Hard xs (Comm data · b) Q δ den) :
    Task.Joint (pairs ws hs) (fun p => task p.1) (fun p => accept p.1 p.2)
      (fun p => let z := view p.1 p.2
                trace C (feed z) X p.1 ∘ read z)
      Q (max α δ * scale + err*den) (den*scale) :=
  corr.joint read hard fun z agree large =>
    (tests _ large).transfer (feed := feed z) (fun _ h => h) agree js nd all cap simple hc hk work bits (read z)

end Parents
end Verity.Transfer
