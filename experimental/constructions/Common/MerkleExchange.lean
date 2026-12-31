module

public import constructions.Common.MerkleCorrect

/-! Commit to a table produced by a program, then serve a read. The
verifier may use the cap when deciding which address to request. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.Common.Merkle
open Verity.Circuit
open Shape (axis)
open scoped Program

variable {Op : Nat → Type} [GateCodec Op] {D R P Q : Shape}
    (leaf : Program Op R D) (hash : Program Op (D.sum D) D)
    (equal : Program Op (D.sum D) (axis 1)) {c k : Nat}
    (produce : Program Op P (Rows R c k))
    (select : Program Op ((Cap D c).sum Q) (axis (c+k)))

def commitTable : Program Op P (((Rows R c k).sum (Layers D c k)).sum (Cap D c)) :=
  program x do
    let table ← produce x
    let (tree,cap) ← prepare leaf hash c k table
    return ((table,tree),cap)

/-- Keep the received cap at the verifier. -/
def request : Program Op ((Cap D c).sum Q) ((Cap D c).sum (axis (c+k))) :=
  program (cap,q) do
    let index ← select (cap,q)
    return (cap,index)

def checkAnswer (c k : Nat) :
    Program Op ((Cap D c).sum ((axis (c+k)).sum (Proof R D k))) (R.sum (axis 1)) :=
  program (cap,index,answer) do
    let ok ← checkProgram leaf hash equal c k (cap,index,answer)
    let row ← (.ret (.left _ (.id R)) : Program Op (Proof R D k) R) answer
    return (row,ok)

/-- The caller uses the row only when the final flag is true. Table
production and address selection can themselves be arbitrary programs. -/
def exchange (prover verifier : Nat) : Program Op (P.sum Q) (R.sum (axis 1)) :=
  program (x,q) do
    let ((table,tree),cap) ← Program.annotate prover (commitTable leaf hash produce) x
    let (saved,index) ← Program.annotate verifier (request select) (cap,q)
    let answer ← Program.annotate prover (answerProgram R D c k) (table,tree,index)
    let result ← Program.annotate verifier (checkAnswer leaf hash equal c k) (saved,index,answer)
    return result

variable {V : Type} (eval : ∀ {n}, Op n → (Fin n → V) → V) (test : V → Bool)

theorem exchange_eq (prover verifier : Nat) (x : P.Pos → V) (q : Q.Pos → V) :
    (exchange leaf hash equal produce select prover verifier).run eval test (Sum.elim x q) =
    let table := produce.run eval test x
    let state := (prepare leaf hash c k).run eval test table
    let cap := state ∘ Sum.inr
    let index := select.run eval test (Sum.elim cap q)
    let answer := (answerProgram (Op := Op) R D c k).run eval test
      (Sum.elim table (Sum.elim (state ∘ Sum.inl) index))
    Sum.elim (answer ∘ Sum.inl)
      ((checkProgram leaf hash equal c k).run eval test (Sum.elim cap (Sum.elim index answer))) := by
  simp only [exchange,commitTable,request,checkAnswer,Program.run_let,Program.run_annotate,
    Program.run_ret,Program.inputs_pair,Program.inputs_left,Program.inputs_right,
    Program.inputs_id,Sum.elim_inl,Sum.elim_inr,Function.comp_def]


/-- Address selection can depend on both the cap and private verifier
input. Once the address is known, the read has its ordinary meaning. -/
theorem exchange_read (prover verifier : Nat) (flag : Bool → V) (ok : ∀ b, test (flag b) = b)
    (refl : ∀ d, equal.run eval test (Sum.elim d d) = fun _ => flag true)
    (x : P.Pos → V) (q : Q.Pos → V) (r : Nat → R.Pos → V)
    (rows : produce.run eval test x = layer (count (count 1 c) k) r)
    (i : Nat) (hi : i < 2^(c+k))
    (choice : let tree := (prepare leaf hash c k).run eval test (produce.run eval test x)
              select.run eval test (Sum.elim (tree ∘ Sum.inr) q) = address flag (c+k) i) :
    (exchange leaf hash equal produce select prover verifier).run eval test (Sum.elim x q) =
      Sum.elim (r i) (fun _ => flag true) := by
  have h := read_after_commit eval test flag ok leaf hash equal refl c k r i hi
  dsimp only at h choice
  rw [exchange_eq]
  dsimp only
  rw [choice,rows,h.1,h.2]

end Constructions.Common.Merkle
