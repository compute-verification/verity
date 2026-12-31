module

public import constructions.FlockTyped.Arithmetic
public import constructions.FlockTyped.Lincheck

/-! One lincheck round. The prover first sends two evaluations. The
verifier updates its claim and releases one challenge. Both tables
are then folded locally with the same received challenge. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Linear
open Verity.Circuit Arithmetic
open scoped Program
open Shape (axis prod batch)

abbrev Tables (n : Nat) := (axis n).sum (axis n)
abbrev Column := Pair.sum Pair

-- Expose both sides of the batch so named wiring can split the state from its outputs.
def scan {S X Y : Shape} (n : Nat) (p : Circuit (S.sum X) (S.sum Y)) :
    Circuit (S.sum (prod (axis n) X)) (S.sum (prod (axis n) Y)) :=
  .scan n p

def wires (I : Shape) : Circuit I I := .ret (.id I)

def unpair (k : Nat) : Circuit (prod (axis k) Pair) (Tables k) :=
  Program.seq (.ret (.transpose (axis k) Pair))
    (.ret (.reshape _ _ (by simp [Tables, Pair, Scalar, Nat.succ_mul])))

/-- View the two tables as four rows, then visit one column at a time. -/
def byColumn (h : Nat) : Circuit (Tables (h+h)) (prod (axis h) Column) :=
  Program.seq (.ret (.reshape _ _ (by simp [Tables, Column, Pair, Scalar, Nat.succ_mul]; omega)))
    (.ret (.transpose Column (axis h)))

/-- A product of two affine factors at one and at infinity. Both
sumchecks use these coefficients, with different weights. -/
def terms : Circuit Column Pair :=
  program ((a,b),c,d) do
    let u ← mul (b,d)
    let x ← add (a,b)
    let y ← add (c,d)
    let v ← mul (x,y)
    return (u,v)

def accumulate : Circuit (Pair.sum Column) (Pair.sum Scalar) :=
  program ((a,b),inputs) do
    let (x,y) ← terms inputs
    let a' ← add (x,a)
    let b' ← add (y,b)
    return ((a',b'),a')

def column (h : Nat) (i : Fin h) : Column.Pos → (Tables (h+h)).Pos :=
  let index (k : Pair.Pos) : Fin (h+h) :=
    match k with
    | .inl _ => ⟨i.val, by omega⟩
    | .inr _ => ⟨i.val + h, by omega⟩
  Sum.map index index

def message (h : Nat) : Circuit (Tables (h+h)) Pair :=
  program tables do
    let z ← zero _ tables
    let rows ← (.ret (.ofFn fun (i,j) => column h i.rev j) :
      Circuit (Tables (h+h)) (prod (axis h) Column)) tables
    let init ← wires Pair (z,z)
    let (q, unused) ← scan h accumulate (init,rows)
    return q

def advance : Circuit (Scalar.sum (Pair.sum Scalar)) Pair :=
  program (claim,q,r) do
    let (a,b) ← wires Pair q
    let e₀ ← add (claim,a)
    let u ← add (e₀,a)
    let e₁ ← add (u,b)
    let rr ← mul (r,r)
    let v ← mul (b,rr)
    let t ← mul (e₁,r)
    let y ← add (v,t)
    let next ← add (y,e₀)
    return (next,r)

def halve : Circuit (Scalar.sum Pair) Scalar :=
  program (r,a,b) do
    let delta ← add (b,a)
    let t ← mul (r,delta)
    let y ← add (a,t)
    return y

def foldColumn : Circuit (Scalar.sum Column) (Scalar.sum Pair) :=
  program (r,c,z) do
    let a ← halve (r,c)
    let b ← halve (r,z)
    return (r,a,b)

def foldBoth (h : Nat) : Circuit ((Tables (h+h)).sum Scalar) (Tables h) :=
  program (tables,r) do
    let rows ← byColumn h tables
    let (unused, cols) ← scan h foldColumn (r,rows)
    let result ← unpair h cols
    return result

def prover := 1
def verifier := 2

def round (h : Nat) : Circuit ((Tables (h+h)).sum Pair) ((Tables h).sum Scalar) :=
  program (tables,claim,r) do
    let q ← Program.annotate prover (message h) tables
    let (next, issued) ← Program.annotate verifier advance (claim,q,r)
    let folded ← Program.annotate prover (foldBoth h) (tables,issued)
    return (folded,next)


/-- Halving binds the high bit first. The final witness row has 64 entries. -/
def width : Nat → Nat
  | 0 => 64
  | n+1 => width n + width n

def split (n : Nat) : Circuit (axis (n+1)) (Scalar.sum (axis n)) :=
  .ret (.ofFn (Sum.elim (fun _ => 0) Fin.succ))

abbrev Inputs (n : Nat) := (Tables (width n)).sum (Scalar.sum (axis n))

def rounds : (n : Nat) → Circuit (Inputs n) ((Tables 64).sum Scalar)
  | 0 =>
    program (tables,claim,unused) do
      return (tables,claim)
  | n+1 =>
    program (tables,claim,challenges) do
      let (r,tail) ← split n challenges
      let (next,a) ← round (width n) (tables,claim,r)
      let result ← rounds n (next,a,tail)
      return result
end Constructions.FlockTyped.Linear
