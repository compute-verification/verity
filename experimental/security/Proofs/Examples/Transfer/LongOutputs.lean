module

public import security.Proofs.Examples.Transfer.LongTransfer
public import security.Proofs.Transfer.FixedOutputs

/-! A complementary bound for a private task with many prescribed
    outputs. The private task can use the very same operands as the
    declared product. Only the challenge lower bound is used. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer.LongDot
open Verity Program Classical SPOT
open EdgeProducts (X Draw Ports)
open FullHash (raw Listed)
open Positive (ids length_ids)
variable {t m n h u maxDegree d e keep r a : Nat}
  {V : Type} [Listed V] {rs : List (V → Bool)}
  {C : CircuitDescription BitOp} {xs : List (Bits h)}

/-- A lower bound for any solver of the approximate problem at
    any one input. The matrix data may be arbitrary constants. -/
theorem challenge_hard (Y : Draw V h → Cell t m × Slot n → Bool)
    (tests : ∀ x, Tests u maxDegree (fun z => Y (x,z))) (_pos : 0 < n) (coins : Uniform rs)
    (depth : d + 1 = 89*a) (retain : keep + 2*u*d*maxDegree + 256*e ≤ t*(m*m))
    (x : Bits h) :
    Task.Hard rs (fun y => ∃ cost < keep*(n*5), (fun r => X (x,r))
      ⟶[BitOp.eval,fun _ => True,cost] y) (near Y e x) 1 (2^a) := by
  rintro y ⟨cost,lt,B,size,feed,pin,ok⟩
  apply Nat.le_of_not_gt
  intro often
  have high : rs.length < 2^a * hits rs (fun z =>
      near Y e x z (trace B feed X (x,z) ∘ pin)) := by
    have eq z : trace B feed X (x,z) ∘ pin = y z := ok z trivial
    simpa only [eq,Nat.one_mul] using often
  have lower := sources Y tests coins depth retain x feed pin high
  exact Nat.not_le_of_gt lt (Nat.le_trans lower (Nat.le_trans (List.length_filter_le _ _) size))

omit [Listed V] in
theorem layout (z : V → Bool) : ∃ f : Ports V h → Fin h ⊕ Bool,
    ∀ x, X (x,z) = raw x ∘ f := by
  refine ⟨Sum.elim id (Sum.inr ∘ z),?_⟩
  intro x
  funext i
  cases i <;> rfl

theorem audited_outputs {Z : Type} {zs : List Z} {check : Draw V h → Z → Prop} {J : Type} {Q : Bits h → J → Bool} {K : Nat}
    (Y : Draw V h → Cell t m × Slot n → Bool)
    (tests : ∀ x, Tests u maxDegree (fun z => Y (x,z)))
    (pos : 0 < n) (coins : Uniform rs)
    (depth : d + 1 = 89*a)
    (retain : keep + 2*u*d*maxDegree + 256*e ≤ t*(m*m))
    (need : SourceBound xs raw Q K 1 (2^a))
    (room : C.computedGates.length < keep*(n*5)+K)
    (feed : C.Gate → Ports V h) (pin : Cell t m × Slot n → C.Gate)
    (out : Z → J → C.Gate)
    (audit : let fail := wrong Y (fun w => trace C feed X w ∘ pin)
             AcceptedOutside (pairs xs rs) zs check (fun _ => id)
               (fun _ w => ¬e < (ids t m).countP (fail w)) 1 (2^a)) :
    Task.Joint (pairs (pairs xs rs) zs) (fun p => p.1.1)
      (fun p => check p.1 p.2)
      (fun p => trace C feed X p.1 ∘ out p.2) (fun x y => y = Q x) 2 (2^a) := by
  let fail := wrong Y (fun w => trace C feed X w ∘ pin)
  have hard := challenge_hard Y tests pos coins depth retain
  let win z (w : Draw V h) := trace C feed X w ∘ out z = Q w.1
  refine joint_after_audit audit win ?_
  intro z
  have main := joint_by_outputs (X := X) (Sum.inl ∘ Sum.inr) (fun _ _ => rfl)
    layout hard need room feed pin (out z)
  rw [Nat.max_self,Nat.one_mul] at main
  simp only [Nat.not_lt]
  exact main

theorem sampled_outputs {J : Type} {Q : Bits h → J → Bool} {K : Nat}
    (Y : Draw V h → Cell t m × Slot n → Bool)
    (tests : ∀ x, Tests u maxDegree (fun z => Y (x,z)))
    (pos : 0 < n) (coins : Uniform rs)
    (security : 0 < a) (depth : d + 1 = 89*a)
    (retain : keep + 2*u*d*maxDegree + 256*e ≤ t*(m*m))
    (nonempty : 0 < t*(m*m)) (enough : t*(m*m) ≤ r*(e+1))
    (need : SourceBound xs raw Q K 1 (2^a))
    (room : C.computedGates.length < keep*(n*5)+K)
    (feed : C.Gate → Ports V h) (pin : Cell t m × Slot n → C.Gate)
    (out : List (Cell t m) × Unit → J → C.Gate) :
    let fail := wrong Y (fun w => trace C feed X w ∘ pin)
    Task.Joint (pairs (pairs xs rs) (pairs (draws (ids t m) (r*a)) [()])) (fun p => p.1.1)
      (fun p => ∀ i ∈ p.2.1, fail p.1 i ≠ true)
      (fun p => trace C feed X p.1 ∘ out p.2) (fun x y => y = Q x) 2 (2^a) := by
  intro fail
  exact audited_outputs Y tests pos coins depth retain need room feed pin out
    (audit_error (ids t m) (r := r) (e := e)
      (by rwa [length_ids]) (by rwa [length_ids]) security fail)

end Verity.Transfer.LongDot
