import security.Proofs.Examples.Transfer.LongTransfer
import security.Proofs.Transfer.FixedOutputs

/-! A complementary bound for a private task with many prescribed
    outputs. The private task can use the very same operands as the
    declared product. Only the challenge lower bound is used. -/
set_option autoImplicit false
namespace Verity.Transfer.LongDot
open Verity Program Classical SPOT
open EdgeProducts (X Draw Ports)
open FullHash (raw Listed)
open Positive (ids length_ids)
variable {t m n h u Δ d e keep r a : Nat}
  {V : Type} [Listed V] {rs : List (V → Bool)}
  {C : CircuitDescription BitOp} {xs : List (Bits h)}

def near (Y : Draw V h → Cell t m × Slot n → Bool) (e : Nat) (x : Bits h)
    (z : V → Bool) (y : Cell t m × Slot n → Bool) :=
  (ids t m).countP (wrong Y (fun _ => y) (x,z)) ≤ e

/-- A lower bound for any solver of the approximate problem at
    any one input. The matrix data may be arbitrary constants. -/
theorem challenge_hard (Y : Draw V h → Cell t m × Slot n → Bool)
    (tests : ∀ x, Tests u Δ (fun z => Y (x,z))) (pos : 0 < n) (coins : Uniform rs)
    (depth : d + 1 = 89*a) (retain : keep + 2*u*d*Δ + 256*e ≤ t*(m*m))
    (x : Bits h) :
    Task.Hard rs (fun y => ∃ g < keep*(n*5), (fun r => X (x,r))
      ⟶[BitOp.eval,fun _ => True,g] y) (near Y e x) 1 (2^a) := by
  rintro y ⟨g,lt,B,size,feed,pin,ok⟩
  apply Nat.le_of_not_gt
  intro often
  have tail : 2^a * (63*128)^(d+1) ≤ 1 * (64*127)^(d+1) := by
    rw [depth,Nat.one_mul,Nat.pow_mul,Nat.pow_mul,← Nat.mul_pow]
    exact Nat.pow_le_pow_left (by decide) a
  have high : 1 * (pairs [x] rs).length < 2^a * hits (pairs [x] rs)
      (fun w => (ids t m).countP (wrong Y (fun w => trace B feed X w ∘ pin) w) ≤ e) := by
    have eq z : trace B feed X (x,z) ∘ pin = y z := ok z trivial
    have same z : wrong Y (fun w => trace B feed X w ∘ pin) (x,z) =
        wrong Y (fun _ => y z) (x,z) := by
      funext i
      unfold wrong
      simp only [eq]
    have map (E : Draw V h → Prop) :
        hits (pairs [x] rs) E = hits rs (fun z => E (x,z)) := by
      simp [pairs,hits,List.countP_map,Function.comp_def]
    rw [map,pairs_length,List.length_singleton,Nat.one_mul rs.length]
    simp only [same]
    exact often
  have le := (transfer (s := 0) (b := ⟨0,0,0,0⟩) (q := 0) (e := e)
    Y tests pos coins tail retain feed pin high).1
  exact Nat.not_le_of_gt lt (Nat.le_trans le size)

theorem audited_outputs {Z : Type} {zs : List Z} {check : Draw V h → Z → Prop} {J : Type} {Q : Bits h → J → Bool} {K : Nat}
    (Y : Draw V h → Cell t m × Slot n → Bool)
    (tests : ∀ x, Tests u Δ (fun z => Y (x,z)))
    (pos : 0 < n) (coins : Uniform rs)
    (depth : d + 1 = 89*a)
    (retain : keep + 2*u*d*Δ + 256*e ≤ t*(m*m))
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
  have layout (z : V → Bool) : ∃ f : Ports V h → Fin h ⊕ Bool,
      ∀ x, X (x,z) = raw x ∘ f := by
    refine ⟨Sum.elim id (Sum.inr ∘ z),?_⟩
    intro x
    funext i
    cases i <;> rfl
  let win z (w : Draw V h) := trace C feed X w ∘ out z = Q w.1
  have all : ∀ z, 2^a * hits (pairs xs rs)
      (fun w => (¬e < (ids t m).countP (fail w)) ∧ win z w) ≤ 1 * (pairs xs rs).length := by
    intro z
    simp only [Nat.not_lt]
    exact joint_by_outputs (X := X) (Sum.inl ∘ Sum.inr) (fun _ _ => rfl)
      layout hard need room feed pin (out z)
  have res := lift_bound (win := win) ⟨id,fun _ _ => rfl⟩ audit all
  simp only [Nat.one_mul,← Nat.two_mul, Nat.mul_assoc] at res
  apply Nat.le_of_mul_le_mul_left _ (Nat.pow_pos (a := 2) (n := a) (by decide))
  rw [Nat.mul_left_comm (2^a) 2]
  exact res

theorem sampled_outputs {J : Type} {Q : Bits h → J → Bool} {K : Nat}
    (Y : Draw V h → Cell t m × Slot n → Bool)
    (tests : ∀ x, Tests u Δ (fun z => Y (x,z)))
    (pos : 0 < n) (coins : Uniform rs)
    (security : 0 < a) (depth : d + 1 = 89*a)
    (retain : keep + 2*u*d*Δ + 256*e ≤ t*(m*m))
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
