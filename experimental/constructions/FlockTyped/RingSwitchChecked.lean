module

public import constructions.FlockTyped.RingSwitchProgram

/-! The ring switch uses column sums in two different directions.
The field program folds from the right, the reference folds from the
left. Associativity and the additive identity suffice for agreement. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Switch
open Verity.Circuit Arithmetic Linear
open Shape (axis prod)

variable {E : Type} [Zero E] [Add E] [Mul E]
  [Std.Associative (α := E) (· + ·)] [Std.LawfulIdentity (· + ·) (0 : E)]

theorem dot_eq {k : Nat} (x y : Fin k → E) :
    run (product k) (Sum.elim x y) =
      scalar ((List.finRange k).foldl (fun a i => a + x i * y i) 0) := by
  rw [product_fin]
  have h := List.foldr_eq_foldl (xs := (List.finRange k).map fun i => x i * y i)
    (f := (· + ·)) (init := 0)
  rw [List.foldl_map,List.foldr_map] at h
  exact congrArg scalar h

def value (s w : Fin 128 → E) : E :=
  (List.finRange 128).foldl (fun a i => a + s i * w i) 0

theorem read_eq (s w : Fin 128 → E) (r : Fin 7 → E) :
    run readSlices (Sum.elim s (Sum.elim w r)) =
      Sum.elim r (Sum.elim s (scalar (value s w))) := by
  unfold readSlices run
  refine Program.run_call (dot_eq s w) ?_
  rw [Program.run_ret]
  simp only [Program.inputs_pair, Program.inputs_left, Program.inputs_right, Program.inputs_id,
    Sum.elim_inl, Sum.elim_inr]
  rfl

theorem claim_eq {d : Nat} (bits : (Bits d).Pos → E) (e : Fin d → E) (w : Fin 128 → E) (r : Fin 7 → E) :
    let s := run (collapse 128 d) (Sum.elim e bits)
    run (oneClaim d) (Sum.elim bits (Sum.elim e (Sum.elim w r))) =
      Sum.elim (Sum.elim s r) (Sum.elim s (scalar (value s w))) := by
  intro s
  unfold oneClaim run
  refine Program.run_call (X := (axis d).sum (Bits d))
    (show run (collapse 128 d) (Sum.elim e bits) = s from rfl) ?_
  refine Program.run_call (read_eq s w r) ?_
  simp only [wires,Program.run_let,Program.run_annotate,Program.run_ret,Program.inputs_pair,
    Program.inputs_left,Program.inputs_right,Program.inputs_id,Sum.elim_inl,Sum.elim_inr]

omit [Std.Associative (α := E) (· + ·)] [Std.LawfulIdentity (· + ·) (0 : E)] in
theorem exchange_run (k d : Nat) (bits : (Bits d).Pos → E) (queries : (prod (axis k) (Query d)).Pos → E)
    (batch : Fin k → E) :
    run (exchange k d) (Sum.elim bits (Sum.elim queries batch)) =
      Sum.elim (fun (i,j) => run (oneClaim d) (Sum.elim bits (fun a => queries (i,a))) j) batch := by
  let answers := run ((oneClaim d).mapWith k) (Sum.elim bits queries)
  unfold exchange run
  refine Program.run_call (X := (Bits d).sum (prod (axis k) (Query d)))
    (show run ((oneClaim d).mapWith k) (Sum.elim bits queries) = answers from rfl) ?_
  simp only [wires,Program.run_let,Program.run_annotate,Program.run_ret,Program.inputs_pair,
    Program.inputs_left,Program.inputs_right,Program.inputs_id,Sum.elim_inl,Sum.elim_inr]
  apply congrArg (fun f => Sum.elim f batch)
  funext ⟨i,j⟩
  exact Program.run_mapWith (eval := eval) (test := fun _ => false) (oneClaim d) k
    (Sum.elim bits queries) i j

variable [OfNat E 1] (S : Constraints) (z : Table S) (pc vc : Fin S.claims → Claim E E S)
  (ch : RingSwitchCoins E S) (mul_zero : ∀ x : E, x * 0 = 0) (mul_one : ∀ x : E, x * 1 = x)

include mul_zero mul_one in
theorem slices_eq (c : Claim E E S) :
    run (collapse 128 (2^(S.m-7))) (Sum.elim (fun y => eqAt c.tail y.val)
      (fun (v,y) => ones (bit z) (128*y.val+v.val))) =
      fun v => (List.finRange (2^(S.m-7))).foldl (fun a y =>
        if bit z (128*y.val + v.val) then a + eqAt c.tail y.val else a) 0 := by
  funext v
  unfold collapse
  erw [Arithmetic.run.eq_def]
  erw [Program.run_seq, Program.run_ret]
  unfold Program.feed
  erw [Function.comp_apply, Wiring.get_ofFn, Program.run_mapWith]
  erw [← Arithmetic.run.eq_def, dot_eq (k := 2^(S.m-7)) (fun y => eqAt c.tail y.val) (fun y => ones (bit z) (128*y.val+v.val))]
  unfold scalar
  congr 1
  funext a y
  unfold ones
  split <;> simp [mul_zero,mul_one,Std.LawfulRightIdentity.right_id]

def output (m : RingSwitchResponse E S) : (Output S.claims).Pos → E :=
  Sum.elim (fun (i,j) => Sum.elim (Sum.elim (m.slices i) (ch.points i))
    (Sum.elim (m.slices i) (scalar (value (m.slices i) (switchWeight (vc i))))) j) ch.batch

include mul_zero mul_one in
theorem exchange_eq (p : Packing E) :
    run (exchange S.claims (2^(S.m-7))) (inputs S z pc vc ch) =
      output S vc ch (ringSwitch p S z pc ch).2 := by
  rw [ringSwitch_eq]
  unfold inputs output
  rw [exchange_run]
  congr 1
  funext ⟨i,j⟩
  dsimp only
  let bits : (Bits (2^(S.m-7))).Pos → E := fun (v,y) => ones (bit z) (128*y.val+v.val)
  erw [claim_eq bits (fun y => eqAt (pc i).tail y.val)
      (switchWeight (vc i)) (ch.points i)]
  unfold bits
  erw [slices_eq S z mul_zero mul_one (pc i)]

include mul_zero mul_one in
/-- Reassemble the prover's next claim and all the verifier's equations.
The two parties can hold different claims when the switch starts. -/
theorem checked_eq (p : Packing E) :
    let y := run (exchange S.claims (2^(S.m-7))) (inputs S z pc vc ch)
    let r := issued S y
    let m := received S y
    (Batched.mk (switchTotal p S (sent S y) r) (switchBasis p S pc r),m) = ringSwitch p S z pc ch ∧
      (Batched.mk (S := S) (E := E) (0 + switchTotal p S m ch) (switchBasis p S vc ch),
        equations S vc y) = checkRingSwitch p S vc m ch := by
  rw [exchange_eq S z pc vc ch mul_zero mul_one p]
  have eq (m : RingSwitchResponse E S) :
      equations S vc (output S vc ch m) = (List.finRange S.claims).map
        (fun i => switchEquation (vc i) (m.slices i)) := by
    simp only [equations,output,Sum.elim_inl,Sum.elim_inr,scalar,switchEquation,value]
    rfl
  dsimp only
  rw [eq,checkRingSwitch_eq]
  constructor
  · rw [ringSwitch_eq]
    rfl
  · rfl

end Constructions.FlockTyped.Switch
