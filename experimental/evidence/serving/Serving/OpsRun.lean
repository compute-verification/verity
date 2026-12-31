module
public import Serving.Ops
public section
open Verity Verity.Serving.Ops Verity.Dataflow
def show' (c : Cost) : String := s!"definitions={c.definitions} bytes={c.bytes} gates={c.gates} tests={c.tests}"
def need {α : Type} : Option α → IO α
  | some a => pure a
  | none => throw (.userError "no execution")
def main : IO UInt32 := do
  let mut ok := true
  IO.println "lookup: rows, width | cost | pruned tree"
  for (k,w) in [(1,1),(2,8),(4,8),(6,8),(8,8)] do
    let entry (i j : Nat) : Bool := (i * 37 + j * 11 + i / 3) % 5 < 2
    for i in ([0, 2^k - 1, (2^k) / 3] : List Nat).eraseDups do
      let (c, y) ← need <| cost (lookup k w) (List.ofFn id) (Sum.elim (fun (a,b) => entry a.val b.val) fun (b,_) => i.testBit b.val)
      if y != (List.range w).map (entry i) then ok := false; IO.println s!"WRONG {k} {w} {i}"
      if i == 0 then IO.println s!"  {2^k} {w} | {show' c} | {k + 3*w*(2^k-1)}"
  IO.println "count known: n, c | binary count | one guard per position"
  for (j,c) in [(4,5),(6,5),(6,63),(10,5),(10,1000)] do
    let n := 2^j
    let tape : (Tape n).Pos → Bool := fun | .inl _ => true | .inr (i,_) => i.val % 3 == 0
    let (a, ya) ← need <| cost (upto (work n) j) [.inl 0] (Sum.elim tape fun b => c.testBit b.val)
    let (b, yb) ← need <| cost (guarded (work n) (n-1)) [.inl 0] (Sum.elim tape fun (i,_) => i.val < c)
    if a.gates != 2*c || b.gates != 2*c || ya != yb then ok := false; IO.println "WRONG"
    IO.println s!"  {n-1} {c} | {show' a} | {show' b}"
  IO.println "stop on data: n, k | skip halves | one guard per position"
  for (j,k) in [(4,3),(6,3),(10,3),(10,700)] do
    let n := 2^j
    let x : (Search n).Pos → Bool := fun | .inl _ | .inr (.inl _) => true | .inr (.inr (i,_)) => i.val + 1 == k
    let ports : List (Search n).Pos := [.inl 0, .inr (.inl 0), .inr (.inr (0,0))]
    let (a, ya) ← need <| cost (untilDone n j) ports x
    let (b, yb) ← need <| cost (scanning n j) ports x
    if a.gates != 3*k || b.gates != 3*k || ya != yb then ok := false; IO.println s!"WRONG {a.gates} {b.gates}"
    IO.println s!"  {n} {k} | {show' a} | {show' b}"
  IO.println "test b then NOT b"
  for v in [false, true] do
    let (c, y) ← need <| cost twice [0] fun _ => v
    if c.gates != 2 || c.tests != 2 || y != [!v] then ok := false; IO.println s!"WRONG {y}"
    IO.println s!"  b={v} {show' c}"
  return if ok then 0 else 1
