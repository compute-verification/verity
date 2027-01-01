import constructions.FlockTyped.ColumnVerifier
import evidence.Constructions.FlockTyped.Arithmetic
import constructions.FlockTyped.InnerProgram
import constructions.FlockTyped.MaskedCompile
import Proofs.Constructions.FlockTyped.Example.Draws

open Constructions.FlockTyped
open Flock (F128)
local instance : Zero F128 := ⟨F128.zero⟩

private def checkColumnUpdates : IO Unit := do
  for n in [0,1,4,9] do
    let js := List.finRange n
    let some p := Arithmetic.reload (Switch.updateColumns n js.length)
      | throw (.userError "column update reader")
    let ports := (List.finRange n).map fun i => (i,0)
    let a := fun i : Fin n => i.val + 2
    for pattern in [0,1,2] do
      let use := fun i j : Fin n => pattern == 1 || (pattern == 2 && (i.val + j.val) % 3 == 0)
      let x := Switch.columnInput js 1 3 a fun i j => (use i j,a j)
      let some t := p.execute FlockTest.tokenOp ports x | throw (.userError "column update flags")
      let some bits := t.advice? | throw (.userError "column update advice")
      let some ⟨d,_⟩ := p.unroll ports bits | throw (.userError "column update unrolling")
      unless bits.length == n*n && d.size == t.circuit.size && d.calls == t.circuit.calls do
        throw (.userError "column update trace")
      let out := Switch.applyColumns 1 3 a use
      for i in js do
        let expected := js.foldl (fun s j => if use i j then s + a j else s) (a i * 4)
        if h : i.val < t.circuit.outputCount then
          unless out[i] == expected && t.trace (t.circuit.output ⟨i.val,h⟩) == .inr expected do
            throw (.userError "column update value")
        else throw (.userError "column update output")

/-- Exercise empty, constant, asymmetric and padded polynomials through the reader. -/
def main : IO Unit := do
  checkColumnUpdates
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
    let compiled := Polynomial.table h μ (js.map point)
    let circuit := Polynomial.columns h.reverse.length μ.reverse.length js.length
    FlockTest.persisted (E := F128) circuit [] fun _ execute => do
      let y ← execute (Sum.elim (Sum.elim (Polynomial.coefficients h) (Polynomial.coefficients μ))
        (fun (i,_) => point (js.get i)))
      let interpreted := List.ofFn fun i : Fin js.length => (y (i,.inl 0), y (i,.inr 0))
      unless interpreted == compiled && interpreted == js.map (IOP.column point p) do
        throw (IO.userError "pad columns disagree")

  let β := Example.coin 905 0
  let pairs := h.zip μ
  let y := List.zipWith (fun u v => u + β*v) h μ
  FlockTest.persisted (E := F128) (Polynomial.combine pairs.length) [] fun _ execute => do
    let mixed ← execute (Polynomial.mixInputs β pairs)
    unless List.ofFn (fun i : Fin pairs.length => mixed (i,0)) == y do
      throw (IO.userError "masked coefficients disagree")

  let q := IOP.column point p 4
  let queries := [(4,q),(1,IOP.column point p 1),(4,(q.1 + 1,q.2))]
  FlockTest.persisted (E := F128) (Polynomial.equations y.reverse.length queries.length) [] fun _ execute => do
    let sides ← execute (Polynomial.equationInputs point y β queries)
    for i in List.finRange queries.length do
      let (j,u,v) := queries.get i
      let a := sides (i,.inl 0)
      let b := sides (i,.inr 0)
      unless a == codeAt y (point j) && b == u + β*v do
        throw (IO.userError "masked equation disagrees")
      unless (a == b) == (i.val != 2) do
        throw (IO.userError "masked equation missed an altered column")

  let t := Example.coin 906 0
  let τ := padDot p.h (List.ofFn p.μ)
  FlockTest.persisted (E := F128) (Polynomial.rowEquation 8) [] fun _ execute => do
    for ys in [y,y.take 3,[]] do
      let sides ← execute (Sum.elim (Polynomial.rowInputs p.h ys)
        (Sum.elim (Linear.scalar β) (Polynomial.pairValues (t,τ))))
      unless sides (.inl 0) == padDot p.h ys && sides (.inr 0) == t + β*τ do
        throw (IO.userError "batched row disagrees")

  -- The row ignores the padding. Every column sees the full Y.
  for ys in [y,y.take 8,y ++ [x]] do
    if h : 8 ≤ ys.reverse.length then
      FlockTest.persisted (E := F128) (Polynomial.innerEquations h queries.length) [] fun _ execute => do
        let sides ← execute (Sum.elim p.h (Sum.elim (Polynomial.pairValues (t,τ))
          (Polynomial.equationInputs point ys β queries)))
        unless sides (.inl (.inl 0)) == padDot p.h ys && sides (.inl (.inr 0)) == t + β*τ do
          throw (IO.userError "shared row disagrees")
        for i in List.finRange queries.length do
          let (j,u,v) := queries.get i
          unless sides (.inr (i,.inl 0)) == codeAt ys (point j) &&
              sides (.inr (i,.inr 0)) == u + β*v do
            throw (IO.userError "shared column disagrees")
    else throw (IO.userError "unexpected short Y")
