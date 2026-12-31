module

public import constructions.FlockTyped.LincheckProduct
public import constructions.FlockTyped.Zerocheck

/-! The plain verifier reads two skip rows and one quadratic per coordinate.
It computes the product claim and the evaluation of C needed by ring switch.
All inverses and skip weights depend only on verifier challenges. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Zerocheck
open Verity.Circuit Arithmetic Linear
open Shape (axis prod batch)
open scoped Program

def pointwise (p : Circuit Pair Scalar) (k : Nat) : Circuit (Tables k) (axis k) :=
  program rows do
    let ps ← (.ret (.ofFn fun (i,j) => Sum.map (fun _ => i) (fun _ => i) j) :
      Circuit (Tables k) (prod (axis k) Pair)) rows
    let sums ← p.map k ps
    let result ← (.ret (.ofFn fun i => (i,0)) : Circuit (prod (axis k) Scalar) (axis k)) sums
    return result

abbrev Rows := (Tables 64).sum (Tables 64)

def start : Circuit Rows Pair :=
  program (rows,v,w) do
    let (ab,c) ← wires (Tables 64) rows
    let total ← pointwise add 64 (ab,c)
    let t ← product 64 (total,v)
    let value ← product 64 (c,w)
    let claim ← add (t,value)
    return (claim,value)

/-- One quadratic at one and infinity, x, the inverse of 1+x, r and 1+r. -/
abbrev Round := Pair.sum (Pair.sum Pair)

def step : Circuit (Scalar.sum Round) Pair :=
  program (claim,q,point,r,complement) do
    let (u,v) ← wires Pair q
    let (x,inverse) ← wires Pair point
    let ux ← mul (u,x)
    let numerator ← add (claim,ux)
    let atZero ← mul (numerator,inverse)
    let a ← mul (atZero,complement)
    let b ← mul (u,r)
    let factor ← mul (r,complement)
    let c ← mul (v,factor)
    let s ← add (a,b)
    let next ← add (s,c)
    return (next,r)

abbrev Input (n : Nat) := Rows.sum (prod (axis n) Round)

/-- The same verifier works on arbitrary replies, including dishonest ones. -/
def claims (n : Nat) : Circuit (Input n) Pair :=
  program (rows,rounds) do
    let (claim,value) ← start rows
    let (final,unused) ← scan n step (claim,rounds)
    return (final,value)

variable {E : Type} [Zero E] [Add E] [Mul E] [OfNat E 1] [Inv E]

def draw (x r : E) : (Pair.sum Pair).Pos → E :=
  Sum.elim (pair x (1 + x)⁻¹) (pair r (1 + r))

def coordinate (q : E × E) (x r : E) : Round.Pos → E :=
  Sum.elim (pair q.1 q.2) (draw x r)

def inputs (skip : SkipDomain E) (pinned : Fin 7 → E) (S : Constraints)
    (m : ZerocheckResponse E S) (ch : ZerocheckCoins E S) : (Input (S.m - 6)).Pos → E :=
  let x := outerPoint pinned ch.outer
  Sum.elim (Sum.elim (Sum.elim m.rowAB m.rowC) (Sum.elim (skip.vanishing ch.z) (skip.other ch.z)))
    fun (i,j) => coordinate (m.rounds i) (x i) (ch.ρ i) j

end Constructions.FlockTyped.Zerocheck
