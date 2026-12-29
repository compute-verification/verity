import security.Proofs.Examples.Transfer.Negative
import security.Proofs.Transfer.Sampling
import security.Proofs.Examples.Transfer.EdgeProducts

/-! The reported products are fixed before both SPOT samples. The set
    of incorrect products can vary with the task input and all masks.
    The prover can choose its private readout after seeing both samples. -/
set_option autoImplicit false
namespace Verity.Transfer.EdgeProducts
open Verity Program FullHash InputComplexity Security SPOT

variable {V J A R : Type} [Listed V] {n d Δ k ℓ q s num den err scale : Nat}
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
    (incident : V → List J) (degree : ∀ v, (incident v).length ≤ Δ)
    (covers : ∀ j v, left j = v ∨ right j = v → j ∈ incident v)
    (ids : List J) (nd : ids.Nodup) (coins : Uniform rs) (data : 0 < xs.length)
    (tail : den * 31^(d+1) ≤ num * 32^(d+1))
    (room : C.computedGates.length ≤ 2*(k-5*d*Δ)+s)
    (hc : 1 ≤ b.cLoc) (hk : 2 ≤ b.kLoc)
    (work : width V+(4*s+q) ≤ b.cTot) (bits : 2*width V+2*(4*s+q) ≤ b.kTot)
    {Q : Bits n → Bits q → Prop} (ban : Task.Hard xs (Within raw · b) Q num den)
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
  have h := joint_from_survivors (out := y) (task := Prod.fst) (α := num) (k := k) (ℓ := ℓ)
    independent outside ids nd (fun _ w j => !(wrong w j))
    (fun _ _ h => Nat.le_of_not_gt h) ban (by
      intro z js uniq len _ E large
      apply transfer port left right apart distinct incident degree covers js uniq
        (s := s) (C := C) (feed := feed z) coins data tail _ large
        (by rw [len]; exact room) hc hk work bits (output z)
      intro j hj
      refine ⟨pin z j,trivial,?_⟩
      intro w hw
      exact (congrFun (before z w) j).trans (by simpa [wrong] using hw j hj))
  rw [Nat.max_self] at h
  exact h


omit [Listed V] in
/-- For negated products, a frequent approximate report bounds the actual
    readout even outside the successful event. Thus at least one of the
    two marginal probabilities is small. Only the verifier bound includes
    sampling and proof error. -/
theorem sampled_negative {e a rate : Nat} (port : V → Fin n ⊕ Bool) (left right : J → V)
    (apart : ∀ i, left i ≠ right i)
    (distinct : ∀ i j, (left j = left i ∨ left j = right i) →
      (right j = left i ∨ right j = right i) → j = i)
    (incident : V → List J) (degree : ∀ v, (incident v).length ≤ Δ)
    (covers : ∀ j v, left j = v ∨ right j = v → j ∈ incident v)
    (ids : List J) (nd : ids.Nodup) (coins : Uniform rs) (data : 0 < xs.length)
    (enough : d+1 ≤ rate*a)
    (tail : den * (2^a * 31^(d+1)) ≤ num * 32^(d+1))
    (room : C.computedGates.length ≤ (ids.length-(4*d*(Δ+1)+2*rate*e))+s)
    (hc : 1 ≤ b.cLoc) (hk : 2 ≤ b.kLoc)
    (work : 3*s+q ≤ b.cTot) (bits : 2*(3*s+q) ≤ b.kTot)
    {Q : Bits n → Bits q → Prop} (ban : Task.Hard xs (Within raw · b) Q num den)
    (feed : A × R → C.Gate → Ports V n) (pin : A × R → J → C.Gate)
    (output : A × R → Fin q → C.Gate) (report : Draw V n → J → Bool)
    (before : ∀ z w, trace C (feed z) X w ∘ pin z = report w)
    (coverage : Coverage sampler first second (fun M => e < ids.countP M) ε)
    (bad : Draw V n → A → (j : J) → Fin (children j) → Prop)
    (forced : ∀ w, ∀ a ∈ first, ∀ j ∈ sampler.stageOne a,
      wrong port left right report w j = true → ∃ u, bad w a j u)
    (accept exception : Draw V n → A × R → Prop)
    (checked : ∀ w z, accept w z → ¬exception w z →
      Selected sampler z (fun j u => ¬bad w z.1 j u))
    (error : scale * hits (pairs (pairs xs rs) (pairs first second)) (fun p => exception p.1 p.2)
      ≤ err * (pairs (pairs xs rs) (pairs first second)).length) :
    let runs := pairs (pairs xs rs) (pairs first second)
    (den*(ε.denominator*scale)) * hits runs (fun p => accept p.1 p.2) ≤
        (num*(ε.denominator*scale)+(ε.numerator*scale+err*ε.denominator)*den)*runs.length ∨
    den * hits runs (fun p => Q p.1.1 (trace C (feed p.2) X p.1 ∘ output p.2)) ≤
        num * runs.length := by
  have outside := sampled coverage (wrong port left right report) bad forced exception checked error
  let y (z : A × R) (w : Draw V n) := trace C (feed z) X w ∘ output z
  apply either_rare (out := y) (task := Prod.fst) (α := num) outside ban
  intro large z
  exact negative_transfer port left right apart distinct incident degree covers ids nd coins enough tail
    (C := C) (feed := feed z) (s := s) (pin z) report (before z)
    (Nat.lt_of_lt_of_le large (Nat.mul_le_mul_left _ (hits.mono _ (fun _ h => Nat.le_of_not_gt h))))
    data room hc hk work bits (output z)

end Verity.Transfer.EdgeProducts
