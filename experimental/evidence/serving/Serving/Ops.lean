module

public import verity.circuits.Serialization
public import verity.circuits.Traversal
public import verity.circuits.Combinators

/-! Individual operations over Core's NAND basis, each with a uniform program.
    `lookup` reads one row of a table. `upto` runs a body a known number of times.
    `untilDone` stops early. `twice` tests a bit and then a wire it determines. -/
@[expose] public section
set_option autoImplicit false
namespace Verity.Serving.Ops
open Verity.Circuit
open scoped Verity.Circuit.Program
open Shape (axis sum prod batch)
open Verity.Program (BitOp)

abbrev Bit := Circuit.Program BitOp
abbrev One := axis 1
variable {S X : Shape}

def nand : Bit (sum One One) One :=
  Circuit.Program.binary BitOp.nand

/-- Carry a state through n items and return the last state. -/
def fold (n : Nat) (step : Bit (sum S X) S) : Bit (batch n S X) S :=
  let each : Bit (sum S X) (sum S (axis 0)) := step ≫ .ret (.append (.id S) (.ofFn (Fin.elim0 ·)))
  .scan n each ≫ .ret (.left _ (.id S))

def repeated (n : Nat) (p : Bit S S) : Bit S S :=
  let step : Bit (sum S (axis 0)) S := .ret (.left _ (.id S)) ≫ p
  .ret (.append (.id S) (.ofFn fun i : Fin n × Fin 0 => i.2.elim0)) ≫ fold n step

/-- Run a body when the flag beside its state is set. -/
def guard (p : Bit S S) : Bit (sum S One) S :=
  .branch (.inr 0) (.ret (.left _ (.id S)) ≫ p) (.ret (.left _ (.id S)))

/-- Halve the table once per index bit, low bit first. Every arm only selects wires. -/
def lookup (k w : Nat) : Bit (batch k (prod (axis (2^k)) (axis w)) One) (axis w) :=
  let half (b : Nat) : Bit (sum (prod (axis (2^k)) (axis w)) One) (prod (axis (2^k)) (axis w)) :=
    .ret (.ofFn fun (i,j) => .inl (⟨(2*i.val+b) % 2^k, Nat.mod_lt _ (Nat.two_pow_pos k)⟩, j))
  fold k (.branch (.inr 0) (half 1) (half 0)) ≫ .ret (.ofFn fun j => (⟨0, Nat.two_pow_pos k⟩, j))

/-- An accumulator and a tape. Each iteration spends one NAND and advances the tape. -/
abbrev Tape (n : Nat) := sum One (prod (axis (n+1)) One)
def head (n : Nat) : Wiring (prod (axis (n+1)) One) One := .ofFn fun _ => (0,0)
def advance (n : Nat) : Bit (prod (axis (n+1)) One) (prod (axis (n+1)) One) := .ret (.rotate n One)
def work (n : Nat) : Bit (Tape n) (Tape n) :=
  program (acc, tape) do
    let first ← (Circuit.Program.ret (head n) : Bit _ _) tape
    let result ← nand (acc, first)
    let rest ← (advance n) tape
    return (result, rest)

/-- Exactly c iterations for a count c of j bits. -/
def upto (p : Bit S S) : (j : Nat) → Bit (sum S (axis j)) S
  | 0 => .ret (.left _ (.id S))
  | j+1 =>
    let top : Wiring (axis (j+1)) One := .ofFn fun _ => Fin.last j
    let low : Wiring (axis (j+1)) (axis j) := .ofFn Fin.castSucc
    .let (guard (repeated (2^j) p)) (.append (.left _ (.id S)) (.right _ top))
      (.ret (.append (.right _ (.id S)) (.left _ (.right _ low))) ≫ upto p j)

/-- One guarded position per possible iteration. -/
def guarded (p : Bit S S) (n : Nat) : Bit (batch n S One) S := fold n (guard p)

/-- Stop when the tape shows a one. The state's flag is `false` once stopped. -/
abbrev Search (n : Nat) := sum One (Tape n)
def probe (n : Nat) : Bit (Search n) (Search n) :=
  -- live := NOT head, computed before the tape advances.
  program (_live, acc, tape) do
    let first ← (Circuit.Program.ret (head n) : Bit _ _) tape
    let live ← nand (first, first)
    let next ← (work n) (acc, tape)
    return (live, next)
def whenLive {n : Nat} (p : Bit (Search n) (Search n)) : Bit (Search n) (Search n) :=
  .branch (.inl 0) p (.ret (.id _))
/-- 2^j iterations at most. Once stopped, skip whole halves. -/
def untilDone (n : Nat) : Nat → Bit (Search n) (Search n)
  | 0 => whenLive (probe n)
  | j+1 => repeated 2 (whenLive (untilDone n j))
def scanning (n j : Nat) : Bit (Search n) (Search n) := repeated (2^j) (whenLive (probe n))

/-- Test b, then test NOT b. Only two circuits are possible. -/
def twice : Bit One One :=
  let flip : Bit One One := program b do
    let n ← nand (b, b)
    return n
  program b do
    let n ← flip b
    let x ← (guard flip) (b, b)
    let y ← (Circuit.Program.branch (.inl 0) (.ret (.right _ (.left _ (.id One))) ≫ flip)
      (.ret (.right _ (.right _ (.id One)))) : Bit (sum One (sum One One)) One) (n, b, x)
    return y

structure Cost where
  definitions : Nat
  bytes : Nat
  gates : Nat
  tests : Nat

/-- Core's execution after a round trip through the file: its circuit's size, and the chosen outputs. -/
def cost {I O : Shape} (p : Bit I O) (ports : List O.Pos) (x : I.Pos → Bool) : Option (Cost × List Bool) := do
  let bytes := p.serialize
  let some (p : Bit I O) := Circuit.Program.deserialize bytes | none
  let c ← p.execute BitOp.eval ports x
  return (⟨p.definitions, bytes.size, c.circuit.size - I.width, c.circuit.tests.length⟩, List.ofFn (c.trace ∘ c.circuit.output))

end Verity.Serving.Ops
