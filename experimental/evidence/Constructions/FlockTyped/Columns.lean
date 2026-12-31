import evidence.Constructions.FlockTyped.Arithmetic
import constructions.FlockTyped.Polynomial
import constructions.FlockTyped.MaskedCompile
import Proofs.Constructions.FlockTyped.Example.Draws

open Constructions.FlockTyped
open Flock (F128)
local instance : Zero F128 := ⟨F128.zero⟩

/-- Exercise empty, constant, asymmetric and padded polynomials through the reader. -/
def main : IO Unit := do
  let x := Example.coin 901 0
  let p := Example.pads 8 0 902
  for cs in [[],[x],Example.coins 903 5,withPadding p.h p.hPad,withPadding p.μ p.μPad] do
    let coeffs := cs.reverse
    FlockTest.persisted (E := F128) (Polynomial.evaluate coeffs.length) [] fun _ execute => do
      let y ← execute (Sum.elim (fun _ => x) fun (i,_) => coeffs.get i)
      unless y 0 == codeAt cs x do throw (IO.userError "column evaluation disagrees")

  let h := withPadding p.h p.hPad
  let μ := withPadding p.μ p.μPad
  let point := Example.coin 904
  for js in [[],[1],[4,1,4]] do
    let circuit := Polynomial.columns h.reverse.length μ.reverse.length js.length
    FlockTest.persisted (E := F128) circuit [] fun _ execute => do
      let y ← execute (Sum.elim (Sum.elim (Polynomial.coefficients h) (Polynomial.coefficients μ))
        (fun (i,_) => point (js.get i)))
      for i in List.finRange js.length do
        let (u,v) := IOP.column point p (js.get i)
        unless y (i,.inl 0) == u && y (i,.inr 0) == v do
          throw (IO.userError "pad column disagrees")
