module

public import constructions.FlockTyped.ZerocheckVerifier

/-! Flock after receipt of the two sumcheck responses. The verifier
checks the product and the linear equation and passes two values to ring
switch. The points and interpolation weights are known from the challenges.
This is a local computation. It does not prescribe when to send a challenge. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Plain
open Verity.Circuit Arithmetic Linear
open Shape (axis prod)
open scoped Program

abbrev Messages (n : Nat) := prod (axis n) (Pair.sum Scalar)
abbrev LinearInput (n : Nat) := Pair.sum ((Messages n).sum (Row.sum (Tables 64)))
abbrev Input (S : Constraints) :=
  (Zerocheck.Input (S.m - 6)).sum (Pair.sum (LinearInput (S.kLog - 6)))
abbrev Output := Pair.sum (Pair.sum Pair)

/-- The verifier uses the same initial claim and round update as the
interactive program. The two row products use the verifier's own weights. -/
def linear (n : Nat) : Circuit (Pair.sum (LinearInput n)) (Scalar.sum Pair) :=
  program (claims,mix,messages,row,coeff,weights) do
    let s ← initial (claims,mix)
    let (rhs,unused) ← scan n advance (s,messages)
    let lhs ← product 64 (row,coeff)
    let value ← product 64 (row,weights)
    return (value,lhs,rhs)

/-- Outputs in order are the product equation, the lincheck equation,
and the two values in the order expected by gather. -/
def sumchecks (S : Constraints) : Circuit (Input S) Output :=
  program (zero,ab,rest) do
    let (claim,c) ← Zerocheck.claims (S.m - 6) zero
    let expected ← mul ab
    let (value,equation) ← linear (S.kLog - 6) (ab,rest)
    return ((claim,expected),equation,value,c)

variable {E : Type} [Zero E] [Add E] [Mul E] [OfNat E 1] [Inv E]

def message (q : E × E) (r : E) : (Pair.sum Scalar).Pos → E :=
  Sum.elim (pair q.1 q.2) (scalar r)

def linearInputs {n : Nat} (α β : E) (q : Fin n → E × E) (r : Fin n → E)
    (row : Fin 64 → E) (coeff : Nat → E) (w : Fin 64 → E) : (LinearInput n).Pos → E :=
  Sum.elim (pair α β) (Sum.elim (fun (i,j) => message (q i) (r i) j)
    (Sum.elim row (Sum.elim (fun i => coeff i.val) w)))

variable (lagrange : E → Fin 64 → E) (skip : SkipDomain E) (pinned : Fin 7 → E)
  (S : Constraints) (z : ZerocheckResponse E S) (l : LincheckResponse E S)
  (cz : ZerocheckCoins E S) (cl : LincheckCoins E S) (fold : RowFold E S)

/-- The only row the verifier needs from the statement. -/
def coefficients : Vector E 64 := fold cz.z cz.ρ cl.α cl.β cl.rounds

/-- Take the computed row as a value so that reading a wire cannot refold the circuit. -/
def inputs (coeff : Vector E 64) : (Input S).Pos → E :=
  Sum.elim (Zerocheck.inputs skip pinned S z cz) (Sum.elim (pair z.a z.b)
    (linearInputs cl.α cl.β l.rounds cl.rounds l.row (coeff.toArray.getD · 0) (lagrange cl.last)))

omit [OfNat E 1] [Inv E] in
theorem linear_eq {n : Nat} (a b α β : E) (q : Fin n → E × E) (r : Fin n → E)
    (row : Fin 64 → E) (coeff : Nat → E) (w : Fin 64 → E) :
    run (linear n) (Sum.elim (pair a b) (linearInputs α β q r row coeff w)) =
      Sum.elim (scalar (rowDot w row)) (pair (dot row coeff) (lincheckRounds r (a*α+b+β) q)) := by
  have h := moveRounds_eq advance (fun (_ : Unit) => update) (fun q _ r => message q r)
    (fun q _ r s => advance_eq s q.1 q.2 r) (a*α+b+β) (fun _ => ()) r q
  simp only [linear,linearInputs,run,Program.run_let,Program.run_ret,Program.feed]
  simp -index only [← run.eq_def,Wiring.get_append,Wiring.get_left_eq,Wiring.get_right_eq,
    Wiring.get_id_eq,Function.comp_id,assoc,Sum.comp_elim,Sum.elim_comp_inl,Sum.elim_comp_inr]
  erw [initial_eq,readRow row coeff,Zerocheck.row_eq row w]
  unfold scan
  erw [h]
  rfl

omit [OfNat E 1] [Inv E] in
private theorem join_eq (u : (Zerocheck.Input (S.m - 6)).Pos → E)
    (a b : E) (v : (LinearInput (S.kLog - 6)).Pos → E) :
    let t := run (Zerocheck.claims (S.m - 6)) u
    let y := run (linear (S.kLog - 6)) (Sum.elim (pair a b) v)
    run (sumchecks S) (Sum.elim u (Sum.elim (pair a b) v)) =
      Sum.elim (Sum.elim (t ∘ Sum.inl) (scalar (a*b)))
        (Sum.elim (y ∘ Sum.inr) (Sum.elim (y ∘ Sum.inl) (t ∘ Sum.inr))) := by
  have mul_ab : run mul (pair a b) = scalar (a*b) := by
    funext i
    exact runMul (pair a b) i
  simp only [sumchecks,run,Program.run_let,Program.run_ret,Program.feed]
  simp -index only [← run.eq_def,Wiring.get_append,Wiring.get_left_eq,Wiring.get_right_eq,
    Wiring.get_id_eq,Function.comp_id,assoc,Sum.comp_elim,Sum.elim_comp_inl,Sum.elim_comp_inr,mul_ab]

/-- Exact agreement for every pair of responses. Both checks are retained
even if a reply is inconsistent with the statement or a preceding reply. -/
theorem sumchecks_eq :
    let (ev,p) := checkZerocheck skip pinned S z cz
    let (ab,es) := checkLincheck lagrange S ev l cl fold
    ∃ lhs rhs, es = [(lhs,rhs)] ∧
      run (sumchecks S) (inputs lagrange skip pinned S z l cz cl (coefficients S cz cl fold)) =
        Sum.elim (pair p.claim (p.a * p.b)) (Sum.elim (pair lhs rhs) (pair ab.value ev.c)) := by
  refine ⟨_,_,rfl,?_⟩
  unfold inputs
  rw [join_eq]
  dsimp only
  have hz := Zerocheck.claims_eq skip pinned S z cz
  dsimp only at hz
  rw [hz, linear_eq]
  rfl

end Constructions.FlockTyped.Plain
