module

public import constructions.FlockTyped.Statement

/-! A statement to run Flock on: seven gates and two ports, under a toy commitment with no security. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Example
open Verity Verity.Security

/-- The product of the parities of two lists of wires. -/
def productOf {g : Nat} (a b : List (Fin g)) : Gate RowOp g :=
  .apply (.product a.length b.length) (Fin.addCases a.get b.get)

theorem productOf_correct {d : CircuitDescription RowOp} {t : d.Trace} {g : d.Gate} {a b : List (Fin g.val)}
    (gate : d.gate g = productOf a b) (follows : d.correctAt RowOp.eval t g) :
    t g = (parity (a.map fun j => t (j.castLE (Nat.le_of_lt g.isLt))) &&
      parity (b.map fun j => t (j.castLE (Nat.le_of_lt g.isLt)))) := by
  simp only [CircuitDescription.correctAt, gate, productOf, RowOp.eval, Fin.addCases_left, Fin.addCases_right] at follows
  have get (l : List (Fin g.val)) : (List.ofFn fun i => t ((l.get i).castLE (Nat.le_of_lt g.isLt))) =
      l.map fun j => t (j.castLE (Nat.le_of_lt g.isLt)) := by
    apply List.ext_getElem <;> simp
  rw [follows, get, get]

/-- The message bits that digest bit i of the toy sums. -/
def toyBits (n i : Nat) : List (Fin n) := (List.finRange n).filter fun j => j.val % 128 == i

/-- **A toy, with no security**: digest bit i is blind bit i plus the message bits at i mod 128. Anyone can open it to
    any message. -/
def toyCommitment : Commitment (Bits 128) 128 := fun _ n x r i => parity (r i :: (toyBits n i).map x)

/-- The circuit of the toy, which has no security: message, blind, the constant one, then one gate a digest bit. -/
def toyCircuit (n : Nat) : CircuitDescription RowOp where
  size := n + 129 + 128
  gate g :=
    if message : g.val < n + 128 then .input
    else if one : g.val = n + 128 then .apply .one Fin.elim0
    else
      have := g.isLt
      let i := g.val - (n + 129)
      productOf (⟨n + i, by omega⟩ :: (toyBits n i).map (Fin.castLE (by omega))) [⟨n + 128, by omega⟩]
  outputCount := 0
  output := Fin.elim0

theorem toy_computes {n : Nat} (slot : Nat) (x : Bits n) (r : Bits 128) (t : (toyCircuit n).Trace)
    (follows : ∀ g, (toyCircuit n).correctAt RowOp.eval t g)
    (message : ∀ i : Fin n, t ⟨i, by show i.val < n + 129 + 128; omega⟩ = x i)
    (blind : ∀ i : Fin 128, t ⟨n + i, by show n + i.val < n + 129 + 128; omega⟩ = r i) (i : Fin 128) :
    t ⟨n + 129 + i, by show n + 129 + i.val < n + 129 + 128; omega⟩ = toyCommitment slot x r i := by
  have one := follows ⟨n + 128, by show n + 128 < n + 129 + 128; omega⟩
  simp [CircuitDescription.correctAt, toyCircuit, RowOp.eval] at one
  have sum := productOf_correct (by
    simp only [toyCircuit]
    rw [dite_eq_right (by omega), dite_eq_right (by omega)]) (follows ⟨n + 129 + i, by show n + 129 + i.val < n + 129 + 128; omega⟩)
  have bits (fits : n ≤ (toyCircuit n).size) (j : Fin n) : t (j.castLE fits) = x j := message j
  have constant (h : n + 128 < (toyCircuit n).size) : t ⟨n + 128, h⟩ = true := one
  have hides (h : n + i.val < (toyCircuit n).size) : t ⟨n + i, h⟩ = r i := blind i
  rw [sum]
  simp [toyCommitment, Function.comp_def, bits, hides, constant, parity, Nat.add_sub_cancel_left]

/-- The toy, which has no security, with its circuit. -/
def toy : CommitmentCircuit toyCommitment where
  circuit _ n := toyCircuit n
  fits _ n := by show n + 128 ≤ n + 129 + 128; omega
  inputs _ n g h := by
    change ((toyCircuit n).gate g).isOperation = false
    simp [toyCircuit, h]
  digest _ n i := ⟨n + 129 + i, by show n + 129 + i.val < n + 129 + 128; omega⟩
  computes slot _ x r t := toy_computes slot x r t
  narrow := by decide

/-- Seven gates: three inputs, the constant one, a product of parities, a sum and a product. -/
def circuit : CircuitDescription RowOp where
  size := 7
  gate
    | ⟨0, _⟩ | ⟨1, _⟩ | ⟨2, _⟩ => .input
    | ⟨3, _⟩ => .apply .one Fin.elim0
    | ⟨4, _⟩ => productOf [0, 1] [1, 2]
    | ⟨5, _⟩ => productOf [4, 0] [3]
    | ⟨6, _⟩ => productOf [4] [5]
    | ⟨_ + 7, h⟩ => absurd h (by omega)
  outputCount := 1
  output _ := 6

/-- An assignment of the inputs, evaluated, and a blind for each port. -/
def opening : circuit.Trace × (Nat → Bits 128) :=
  let values := run circuit fun i => i != 1
  (fun g => values.getD g false, fun p i => (p + i.val) % 3 == 0)

/-- Every gate claimed, the inputs committed in one port and the last gate in another. -/
def statement : DecidedStatement circuit toyCommitment where
  inside _ := True
  ports :=
    let ports : List (Port (Fin 7)) := [⟨0, [0, 1, 2]⟩, ⟨1, [6]⟩]
    ports.zipIdx.map fun (p, i) => (p, toyCommitment p.slot (p.read opening.1) (opening.2 i))
  decides _ := .isTrue trivial

end Constructions.FlockTyped.Example
