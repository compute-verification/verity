module

public import security.Proofs.Transfer.Sampling
public import security.Proofs.Examples.Transfer.EdgeProducts

/-! The reported products are fixed before both SPOT samples. The set
    of incorrect products can vary with the task input and all masks.
    The prover can choose its private readout after seeing both samples. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer.EdgeProducts
open Verity Program FullHash InputComplexity Security SPOT

variable {V J A R : Type} [Listed V] {n d maxDegree k ℓ q s num den err scale : Nat}
  {C : CircuitDescription BitOp} {xs : List (Bits n)} {rs : List (V → Bool)}
  {b : Cost} {children : J → Nat} {sampler : SamplingDesign A R children}
  {first : List A} {second : List R} {ε : ErrorRate}

/-- At least ℓ of N products survive on a tolerable draw. For each
    collection of k products use the same transfer, allowing two extra
    NANDs of slack per omitted product. The sampling and local-proof
    errors enter once, regardless of the number of collections. -/
theorem sampled_security (port : V → Fin n ⊕ Bool) (left right : J → V)
    (apart : ∀ i, left i ≠ right i)
    (distinct : ∀ i j, (left j = left i ∨ left j = right i) →
      (right j = left i ∨ right j = right i) → j = i)
    (incident : V → List J) (degree : ∀ v, (incident v).length ≤ maxDegree)
    (covers : ∀ j v, left j = v ∨ right j = v → j ∈ incident v)
    (ids : List J) (nd : ids.Nodup) (coins : Uniform rs) (data : 0 < xs.length)
    (tail : den * 31^(d+1) ≤ num * 32^(d+1))
    (room : C.computedGates.length ≤ 2*(k-5*d*maxDegree)+s)
    (hc : 1 ≤ b.cLoc) (hk : 2 ≤ b.kLoc)
    (work : width V+(4*s+q) ≤ b.cTot) (bits : 2*width V+2*(4*s+q) ≤ b.kTot)
    {Q : Bits n → Bits q → Prop} (ban : Task.Hard xs (Comm raw · b) Q num den)
    (feed : A × R → C.Gate → Ports V n) (pin : A × R → J → C.Gate)
    (output : A × R → Fin q → C.Gate) (report : Draw V n → J → Bool)
    (before : ∀ z w, trace C (feed z) X w ∘ pin z = report w)
    (coverage : Coverage sampler first second (fun M => ids.countP (fun i => !(M i)) < ℓ) ε)
    (bad : Draw V n → A → (j : J) → Fin (children j) → Prop)
    (forced : ∀ w, ∀ a ∈ first, ∀ j ∈ sampler.stageOne a,
      report w j ≠ T port left right w j → ∃ u, bad w a j u)
    (accept exception : Draw V n → A × R → Prop)
    (checked : ∀ w z, accept w z → ¬exception w z →
      Selected sampler z (fun j u => ¬bad w z.1 j u))
    (error : scale * hits (pairs (pairs xs rs) (pairs first second)) (fun p => exception p.1 p.2)
      ≤ err * (pairs (pairs xs rs) (pairs first second)).length) :
    Task.Joint (pairs (pairs xs rs) (pairs first second)) (fun p => p.1.1)
      (fun p => accept p.1 p.2) (fun p => trace C (feed p.2) X p.1 ∘ output p.2)
      Q (choose ids.length k * num * (ε.denominator*scale) +
        (ε.numerator*scale+err*ε.denominator)*(choose ℓ k*den))
        (choose ℓ k*den*(ε.denominator*scale)) := by
  let wrong (w : Draw V n) (j : J) := decide (report w j ≠ T port left right w j)
  have outside := sampled coverage wrong bad
    (fun w a ha j hj h => forced w a ha j hj (of_decide_eq_true h)) exception checked error
  let y (z : A × R) (w : Draw V n) := trace C (feed z) X w ∘ output z
  have independent : IndependentView (pairs first second) (fun _ : Draw V n => id) :=
    ⟨id,fun _ _ => rfl⟩
  have h := joint_from_survivors (out := y) (task := Prod.fst) (Q := Q) (num := num) (den := den) (k := k) (ℓ := ℓ)
    independent outside ids nd (fun _ w j => !(wrong w j))
    (fun _ _ h => Nat.le_of_not_gt h) (by
      intro z js uniq len _ E
      rw [← Nat.max_self num]
      apply on_matches ban
      intro large
      apply transfer port left right apart distinct incident degree covers js uniq
        (s := s) (C := C) (feed := feed z) coins data tail _ large
        (by rw [len]; exact room) hc hk work bits (output z)
      intro j hj
      refine ⟨pin z j,trivial,?_⟩
      intro w hw
      exact (congrFun (before z w) j).trans (by simpa [wrong] using hw j hj))
  exact h

end Verity.Transfer.EdgeProducts
