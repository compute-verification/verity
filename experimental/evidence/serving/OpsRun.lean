module
public import evidence.serving.Ops
public section
open Verity Verity.Serving.Ops Verity.Dataflow
def show' (c : Cost) : String := s!"nodes={c.nodes} gates={c.gates} tests={c.tests} outputs={c.outputs}"
def main : IO UInt32 := do
  let mut ok := true
  IO.println "lookup: rows, width, index | cost | pruned tree"
  for (k,w) in [(1,1),(2,8),(4,8),(6,8),(8,8)] do
    let entry (i j : Nat) : Bool := (i * 37 + j * 11 + i / 3) % 5 < 2
    for i in ([0, 2^k - 1, (2^k) / 3] : List Nat).eraseDups do
      let some (c, y) := cost (lookup k w) (Sum.elim (fun (a,b) => entry a.val b.val) fun (b,_) => i.testBit b.val) | throw (.userError "no execution")
      if y != (List.range w).map (entry i) then ok := false; IO.println s!"WRONG {k} {w} {i}"
      if i == 0 && (k != 1 || c.tests == 1) then
        IO.println s!"  {2^k} {w} | {show' c} | {k + 3*w*(2^k-1)}"
  IO.println "count known: n, c | binary count | one guard per position"
  for (j,c) in [(4,5),(6,5),(6,63),(10,5),(10,1000)] do
    let n := 2^j
    let tape : Tape n → Bool := fun | .inl _ => true | .inr i => i.val % 3 == 0
    let some (a, ya) := cost (upto (work (n := n)) j) (Sum.elim tape fun b => c.testBit b.val) | throw (.userError "no execution")
    let some (b, yb) := cost (guarded (work (n := n)) (n-1)) (Sum.elim tape fun i => i.val < c) | throw (.userError "no execution")
    if a.gates != c || b.gates != c || ya.head? != yb.head? then ok := false; IO.println "WRONG"
    IO.println s!"  {n-1} {c} | {show' a} | {show' b}"
  IO.println "stop on data: n, k | skip halves | one guard per position"
  for (j,k) in [(4,3),(6,3),(10,3),(10,700)] do
    let n := 2^j
    let x : Search n → Bool := fun | .inl b => b | .inr (.inl _) => true | .inr (.inr i) => i.val + 1 == k
    let some (a, ya) := cost (untilDone (n := n) j) x | throw (.userError "no execution")
    let some (b, yb) := cost (scanning (n := n) j) x | throw (.userError "no execution")
    if a.gates != 2*k || b.gates != 2*k || ya != yb then ok := false; IO.println s!"WRONG {a.gates} {b.gates}"
    IO.println s!"  {n} {k} | {show' a} | {show' b}"
  IO.println "test b then NOT b"
  for v in [false, true] do IO.println s!"  b={v} {(cost twice fun _ => v).map (show' ·.1)}"
  return if ok then 0 else 1
