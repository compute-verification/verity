module

public import constructions.ForcedReads.Respond
public import constructions.PearlPlus.Masked
public import verity.circuits.Serialization
public import verity.circuits.Traversal
meta import verity.circuits.Serialization
meta import verity.circuits.Traversal
meta import constructions.ForcedReads.Respond
meta import constructions.PearlPlus.Masked

/-! Compose two local programs. The caller supplies the masks, key, encoding
    and read challenge. The output retains both responses for separate checks. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.Examples
open Verity.Circuit Shape
open scoped Verity.Circuit.Program
open Common (Matrix)
open PearlPlus.Modular
variable {m k n : Nat} {K E S D : Shape}

/-- The read supplies the right operand. Both response bundles stay visible. -/
def readAndMultiply (decode : Program Op (sum K E) (matrix k n))
    (hash : Program Op (sum S E) D) :
    Program Op (sum (matrix m k) (sum (matrix k n) (sum (matrix m k) (sum K (sum E S)))))
      (sum (matrix m n) (sum (matrix m n) D)) :=
  program (L, R, A, request) do
    let (B, d) ← Program.annotate 0 (ForcedReads.respond decode hash) request
    let (Y, T) ← product (L, R, A, B)
    return (Y, T, d)

/-- Any programs implementing the decode and digest equations suffice.
    No property of either response as evidence of work is used. -/
theorem readAndMultiply_eq {decode : Program Op (sum K E) (matrix k n)}
    {hash : Program Op (sum S E) D}
    (L : Matrix UInt16 m k) (R : Matrix UInt16 k n)
    (A : Matrix UInt16 m k) (B : Matrix UInt16 k n)
    {key : K.Pos → UInt16} {enc : E.Pos → UInt16} {s : S.Pos → UInt16} {d : D.Pos → UInt16}
    (hd : decode.run eval (fun _ => false) (Sum.elim key enc) = entries B)
    (hh : hash.run eval (fun _ => false) (Sum.elim s enc) = d) :
    (readAndMultiply decode hash).run eval (fun _ => false)
        (Sum.elim (entries L) (Sum.elim (entries R)
          (Sum.elim (entries A) (Sum.elim key (Sum.elim enc s))))) =
      Sum.elim (entries (Common.matmul dot A B)) (Sum.elim (entries (values L R A B).2) d) := by
  have read := ForcedReads.respond_eq hd hh
  rw [← Program.run_annotate 0] at read
  unfold readAndMultiply
  refine Program.run_call read ?_
  refine Program.run_call (product_eq L R A B) ?_
  rw [Program.run_ret]
  simp only [Program.inputs_pair, Program.inputs_left, Program.inputs_right, Program.inputs_id,
    Sum.elim_inl, Sum.elim_inr]
  rfl

/-! Example over the same word operations. The encoding is key minus B.
    A one-row challenge multiplies the encoding to give the read response. -/
namespace ModularRead

def codec : ForcedReads.Codec (Matrix UInt16 k n) (Matrix UInt16 k n) (Matrix UInt16 k n) where
  encode K B i j := K i j - B i j
  decode K E i j := K i j - E i j
  decode_encode := by intros; funext i j; grind
  encode_decode := by intros; funext i j; grind

def decode : Program Op (sum (matrix k n) (matrix k n)) (matrix k n) :=
  Program.zipMatrix (Program.binary Op.sub)

def digest : Program Op (sum (matrix 1 k) (matrix k n)) (matrix 1 n) :=
  Program.matmul (.annotate 2 (inner k))

theorem correct (L : Matrix UInt16 m k) (R : Matrix UInt16 k n)
    (A : Matrix UInt16 m k) (B K : Matrix UInt16 k n) (s : Matrix UInt16 1 k) :
    let E := codec.encode K B
    (readAndMultiply decode digest).run eval (fun _ => false)
      (Sum.elim (entries L) (Sum.elim (entries R)
        (Sum.elim (entries A) (Sum.elim (entries K) (Sum.elim (entries E) (entries s)))))) =
      Sum.elim (entries (Common.matmul dot A B))
        (Sum.elim (entries (values L R A B).2) (entries (Common.matmul dot s E))) := by
  intro E
  apply readAndMultiply_eq L R A B
  · have eq : decode.run eval (fun _ => false) (Sum.elim (entries K) (entries E)) =
        entries (codec.decode K E) :=
      Program.zipMatrix_correct (· - ·) (fun x y => binary_eq .sub x y) K E
    simpa only [E, codec.decode_encode] using eq
  · unfold digest
    apply Program.matmul_correct dot
    intro x y
    rw [Program.run_annotate]
    exact inner_eq x y

end ModularRead

-- A rectangular product with wraparound in both the mask and the product.
example :
  let A : Matrix UInt16 1 2 := fun _ i => #v[65535,2][i]
  let B : Matrix UInt16 2 3 := fun i j => #v[#v[2,3,4],#v[1,5,2]][i][j]
  let (Y,T) := multiply (fun _ _ => 1) (fun _ _ => 2) A B
  List.ofFn (Y 0) = [0,7,0] ∧ List.ofFn (T 0) = [9,21,12] := by
  intro A B
  rw [multiply_eq]
  decide +revert

-- Only word gates occur in these programs. The executor reserves the left
-- summand for flags. Every input and every gate result here is a word.
private def words : ∀ {n}, Op n → (Fin n → Bool ⊕ UInt16) → Bool ⊕ UInt16
  | _, op, x => .inr (eval op fun i => (x i).elim (fun b => if b then 1 else 0) id)

private def check {I O : Shape} (p : Program Op I O) (x : I.Pos → UInt16)
    (expected : List UInt16) (tags : List Nat) : Bool := Id.run do
  let some q := (Program.deserialize p.serialize : Option (Program Op I O)) | return false
  let ports := List.ofFn O.order.name
  let some c := q.execute words ports (Sum.inr ∘ x) | return false
  let some d := q.unroll ports [] | return false
  return q.serialize.data == p.serialize.data && c.decisionBits? == some [] &&
    ports.map (q.run eval (fun _ => false) x) == expected &&
    List.ofFn (c.trace ∘ c.circuit.output) == expected.map Sum.inr &&
    d.calls == c.circuit.calls && d.calls.map (·.tag) == tags && d.size == c.circuit.size &&
    List.ofFn (Fin.val ∘ d.output) == List.ofFn (Fin.val ∘ c.circuit.output)

#guard check (inner 0) (Sum.elim (row Fin.elim0) (row Fin.elim0)) [0] []

-- Tag 0 encloses the read. Tag 2 marks its three response entries.
-- Each of the three products contributes one tag 1 per output entry.
#guard Id.run do
  let A : Matrix UInt16 2 2 := fun i j => #v[#v[65535,2],#v[3,4]][i][j]
  let B : Matrix UInt16 2 3 := fun i j => #v[#v[2,3,4],#v[1,5,2]][i][j]
  let L : Matrix UInt16 2 2 := fun _ _ => 1
  let R : Matrix UInt16 2 3 := fun _ _ => 2
  let K : Matrix UInt16 2 3 := fun _ _ => 10
  let s : Matrix UInt16 1 2 := fun _ j => #v[2,3][j]
  let E := ModularRead.codec.encode K B
  let y := [0,7,0,10,29,20,9,21,12,31,55,44]
  let dots := List.replicate 18 1
  return check (product (m := 2) (k := 2) (n := 3))
    (Sum.elim (entries L) (Sum.elim (entries R) (Sum.elim (entries A) (entries B)))) y dots &&
    check (readAndMultiply (m := 2) (k := 2) (n := 3) ModularRead.decode ModularRead.digest)
      (Sum.elim (entries L) (Sum.elim (entries R)
        (Sum.elim (entries A) (Sum.elim (entries K) (Sum.elim (entries E) (entries s))))))
      (y ++ [43,29,36]) ([0,2,2,2] ++ dots)

end Constructions.Examples
