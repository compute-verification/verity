module

public import evidence.serving.Close

/-! Individual operations over Core's NAND basis, each with a uniform program.
    `lookup` reads one row of a table. `upto` runs a body a known number of times.
    `untilDone` stops early. `twice` tests a bit and then a wire it determines. -/
@[expose] public section
set_option autoImplicit false
namespace Verity.Serving.Ops
open Dataflow Dataflow.Program
open Verity.Program (BitOp)

abbrev Bit := Code BitOp Empty
def nand : Bit (Fin 2) Unit := .prim (.action .nand)

/-- Halve the table once per index bit, low bit first. Every arm only selects wires. -/
def lookup (k w : Nat) : Bit ((Fin (2^k) × Fin w) ⊕ (Fin k × Unit)) (Fin w) :=
  let half (b : Nat) : Bit ((Fin (2^k) × Fin w) ⊕ Unit) (Fin (2^k) × Fin w) :=
    .ret fun (i,j) => .inl (⟨(2*i.val+b) % 2^k, Nat.mod_lt _ (Nat.two_pow_pos k)⟩, j)
  fold k (.branch (.inr ()) (half 1) (half 0)) ≫ .ret fun j => (⟨0, Nat.two_pow_pos k⟩, j)

/-- An accumulator and a tape. Each iteration spends one NAND and advances the tape. -/
abbrev Tape (n : Nat) := Unit ⊕ Fin (n+1)
def work {n : Nat} : Bit (Tape n) (Tape n) :=
  .let nand (fun i => if i = 0 then .inl () else .inr 0) <| .ret fun
    | .inl _ => .inr ()
    | .inr i => .inl (.inr ⟨(i.val+1) % (n+1), Nat.mod_lt _ (Nat.succ_pos _)⟩)

def repeated {S : Type} (n : Nat) (p : Bit S S) : Bit S S :=
  (fold n (p.rewire (Sum.inl : S → S ⊕ Empty))).rewire (Sum.elim id (Empty.elim ∘ Prod.snd))

/-- Exactly c iterations for a count c of j bits. -/
def upto {S : Type} (p : Bit S S) : (j : Nat) → Bit (S ⊕ Fin j) S
  | 0 => .ret Sum.inl
  | j+1 =>
    .let (.branch (.inr (Fin.last j)) ((repeated (2^j) p).rewire Sum.inl) (.ret Sum.inl)) id <|
    (upto p j).rewire (Sum.elim Sum.inr fun i => .inl (.inr i.castSucc))

/-- One guarded position per possible iteration. -/
def guarded {S : Type} (p : Bit S S) (n : Nat) : Bit (S ⊕ Fin n) S :=
  fold n (.branch (.inr ()) (p.rewire Sum.inl) (.ret Sum.inl)) |>.rewire
    (Sum.elim Sum.inl fun (i : Fin n × Unit) => .inr i.1)

/-- Stop when the tape shows a one. The state's flag is `false` once stopped. -/
abbrev Search (n : Nat) := Bool ⊕ Tape n
def probe {n : Nat} : Bit (Search n) (Search n) :=
  -- live := NOT head, computed before the tape advances.
  .let nand (fun _ => .inr (.inr 0)) <|
  .let work (fun t => .inl (.inr t)) <| .ret fun
    | .inl true => .inl (.inr ())
    | .inl false => .inl (.inl (.inl false))
    | .inr t => .inr t
def whenLive {n : Nat} (p : Bit (Search n) (Search n)) : Bit (Search n) (Search n) :=
  .branch (.inl true) p (.ret id)
/-- 2^j iterations at most. Once stopped, skip whole halves. -/
def untilDone {n : Nat} : Nat → Bit (Search n) (Search n)
  | 0 => whenLive probe
  | j+1 => repeated 2 (whenLive (untilDone j))
def scanning {n : Nat} (j : Nat) : Bit (Search n) (Search n) := repeated (2^j) (whenLive probe)

/-- Test b, then test NOT b. Only two circuits are possible. -/
def twice : Bit Unit Unit :=
  let gate : Bit (Unit ⊕ Unit) Unit := .let nand (fun _ => .inl ()) (.ret Sum.inr)
  .let nand (fun _ => ()) <|
  .let (.branch (.inl ()) gate (.ret Sum.inl)) id <|
  .branch (.inl (.inr ())) (gate.rewire Sum.inl) (.ret Sum.inr)

structure Cost where
  nodes : Nat
  gates : Nat
  tests : Nat
  outputs : Nat
  deriving Repr

def size {I O : Type} : Bit I O → Nat
  | .prim _ | .ret _ => 1
  | .let p _ q | .branch _ p q => size p + size q + 1
  | .scan _ p | .annotate _ p => size p + 1

/-- Core's execution of the closed program: its circuit's size, and its outputs. -/
def cost {I O : Type} [i : Numbering I] [Numbering O] (p : Bit I O) (x : I → Bool) : Option (Cost × List Bool) :=
  (Program.closed BitOp.eval (close p) (x ∘ i.name) []).map fun ⟨_, h⟩ =>
    (⟨size p, h.operations, h.tests.length, h.outputs.length⟩, h.sent)

end Verity.Serving.Ops
