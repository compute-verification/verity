module

public import constructions.FlockTyped.Multilinear
public import constructions.FlockTyped.LincheckRound
public import constructions.FlockTyped.Link

/-! Evaluate a public region by contracting its free coordinates first,
then its block coordinates. Each equality table is computed once. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Link
open Verity.Circuit Arithmetic Linear
open Shape (axis prod)
open scoped Program

abbrev Input (b f : Nat) :=
  Scalar.sum ((axis b).sum ((axis f).sum (prod (Size b) (Size f))))

def value (b f : Nat) : Circuit (Input b f) Scalar :=
  program (one,x,y,bits) do
    let rows ← equality b (one,x)
    let cols ← equality f (one,y)
    let sums ← mapScalar (innerProduct (2^f)) (2^b) (cols,bits)
    let z ← innerProduct (2^b) (rows,sums)
    return z

variable {E : Type} [Zero E] [Add E] [Mul E] [OfNat E 1]
  (mul_zero : ∀ x : E, x * 0 = 0) (mul_one : ∀ x : E, x * 1 = x)
  (add_zero : ∀ x : E, x + 0 = x)

def inputs (S : Constraints) (R : Region S.kLog S.blocksLog) (r : Fin (24 + S.blocksLog) → E) :
    (Input S.blocksLog R.free.length).Pos → E :=
  Sum.elim (scalar 1) (Sum.elim (fun i => r ⟨24+i.val, by omega⟩)
    (Sum.elim (fun t => r ⟨t.val, by have := R.few; omega⟩) fun (o,i) => if R.bits o i then 1 else 0))

include mul_zero mul_one add_zero in
theorem rows_eq (b f : Nat) (y : Fin f → E) (mask : Fin (2^b) → Fin (2^f) → Bool) :
    run (mapScalar (innerProduct (2^f)) (2^b))
      (Sum.elim (fun i => eqAt y i.val) fun (o,i) => if mask o i then 1 else 0) =
    fun o => (List.finRange (2^f)).foldl (fun a i => if mask o i then a + eqAt y i.val else a) 0 := by
  funext o
  refine (mapScalar_eq (innerProduct (2^f)) (2^b) (fun i => eqAt y i.val)
    (fun j i => if mask j i then 1 else 0) o).trans ?_
  rw [innerProduct_eq]
  unfold scalar
  congr 1
  funext a i
  split <;> simp [mul_zero,mul_one,add_zero]

include mul_zero mul_one add_zero in
theorem value_eq (S : Constraints) (R : Region S.kLog S.blocksLog) (r : Fin (24 + S.blocksLog) → E) :
    run (value S.blocksLog R.free.length) (inputs S R r) = scalar (regionValue S R r) := by
  let x := fun i : Fin S.blocksLog => r ⟨24+i.val, by omega⟩
  let y := fun t : Fin R.free.length => r ⟨t.val, by have := R.few; omega⟩
  let sums := fun o => (List.finRange (2^R.free.length)).foldl (fun a i =>
    if R.bits o i then a + eqAt y i.val else a) 0
  have h := rows_eq mul_zero mul_one add_zero S.blocksLog R.free.length y R.bits
  unfold value run inputs
  refine Program.run_call (equality_eq _ x) ?_
  refine Program.run_call (equality_eq _ y) ?_
  refine Program.run_call h ?_
  refine Program.run_call (innerProduct_eq (2^S.blocksLog) (fun i => eqAt x i.val) sums) ?_
  rw [Program.run_ret,Program.inputs_right,Program.inputs_id]
  rfl

abbrev Output (S : Constraints) := Scalar.sum ((Size 6).sum (axis (S.m-6)))

def data (S : Constraints) (R : Region S.kLog S.blocksLog) (r : Fin (24 + S.blocksLog) → E) :
    ((Input S.blocksLog R.free.length).sum (Scalar.sum (axis S.m))).Pos → E :=
  Sum.elim (inputs S R r) (Sum.elim (scalar 1) (regionPoint S R r))

/-- Specialize the wiring to the public region. Ports 0 and 1 supply the
field constants, and the remaining ports carry the challenge coordinates. -/
def region (S : Constraints) (R : Region S.kLog S.blocksLog) :
    Circuit (axis (24 + S.blocksLog + 2)) (Output S) :=
  program r do
    let (a,one,p) ← (.ret (.ofFn (data S R (fun i => i.succ.succ))) :
      Circuit (axis (24 + S.blocksLog + 2))
        ((Input S.blocksLog R.free.length).sum (Scalar.sum (axis S.m)))) r
    let (lo,hi) ← (.ret (.ofFn (Sum.elim
      (fun i => ⟨i.val, by have := S.six; unfold Constraints.m; omega⟩)
      (fun j => ⟨6+j.val, by omega⟩))) :
      Circuit (axis S.m) ((axis 6).sum (axis (S.m-6)))) p
    let z ← value S.blocksLog R.free.length a
    let w ← equality 6 (one,lo)
    return (z,w,hi)

def ports {n : Nat} (r : Fin n → E) : Fin (n+2) → E :=
  Fin.cases 0 (Fin.cases 1 r)

theorem data_eq (S : Constraints) (R : Region S.kLog S.blocksLog) (r : Fin (24 + S.blocksLog) → E) :
    run (.ret (.ofFn (data S R (fun i => i.succ.succ))) :
      Circuit (axis (24 + S.blocksLog + 2))
        ((Input S.blocksLog R.free.length).sum (Scalar.sum (axis S.m)))) (ports r) = data S R r := by
  funext j
  rw [run,Program.run_ret,Program.feed,Function.comp_apply,Wiring.get_ofFn]
  have h : ports r 1 = 1 := by rfl
  rcases j with (j|i|t|⟨o,i⟩)|j|j <;> simp only [data,inputs,scalar,Sum.elim_inl,Sum.elim_inr,h]
  all_goals try unfold regionPoint
  all_goals repeat' first | rfl | split

def read (S : Constraints) (out : (Output S).Pos → E) : Claim E E S :=
  ⟨out (.inl 0), fun i => out (.inr (.inl i)), fun j => out (.inr (.inr j))⟩

include mul_zero mul_one add_zero in
theorem region_eq (S : Constraints) (R : Region S.kLog S.blocksLog) (r : Fin (24 + S.blocksLog) → E) :
    read S (run (region S R) (ports r)) = regionClaim S R r := by
  let p := regionPoint S R r
  let low := fun i : Fin 6 => p ⟨i.val, by have := S.six; unfold Constraints.m; omega⟩
  suffices h : run (region S R) (ports r) = Sum.elim (scalar (regionValue S R r))
      (Sum.elim (fun i => eqAt low i.val) (fun j => p ⟨6+j.val, by omega⟩)) by rw [h]; rfl
  unfold region run
  refine Program.run_call (data_eq S R r) ?_
  rw [Program.run_let,Program.run_ret]
  simp only [Wiring.get_right,Wiring.get_id,Program.feed,Function.comp_def,
    Wiring.get_ofFn,data,Sum.elim_inr]
  refine Program.run_call (value_eq mul_zero mul_one add_zero S R r) ?_
  refine Program.run_call (equality_eq 6 low) ?_
  rw [Program.run_ret]
  simp only [Program.inputs_pair,Program.inputs_left,Program.inputs_right,Program.inputs_id,
    Sum.elim_inl,Sum.elim_inr]
  rfl

/-- Two challenges per region, in the order expected by ring switch. -/
def claims (S : Constraints) (points : LinkPoints E S) (i : Fin (2 * S.regions.length)) : Claim E E S :=
  collect (M := Id) (region S (S.regions.get ⟨i.val / 2, by omega⟩))
    (ports (points ⟨i.val % 2, by omega⟩)) (read S)

include mul_zero mul_one add_zero in
theorem claims_eq (S : Constraints) (points : LinkPoints E S) :
    claims S points = link S points := by
  funext i
  rw [claims, collect_eq, region_eq mul_zero mul_one add_zero]
  rfl

end Constructions.FlockTyped.Link
