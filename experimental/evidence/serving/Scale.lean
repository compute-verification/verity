module
public import evidence.serving.Serve
public section
open Verity.Serving Verity.Dataflow
/-- Wire selections in the tree, and how many of them. -/
def selections {G : Type → Type → Type 1} {Tag I O : Type} : Program G Tag I O → Nat
  | .prim _ => 0
  | .ret _ => 1
  | .let p _ q => selections p + selections q + 1
  | .branch _ p q => selections p + selections q
  | .scan _ p | .annotate _ p => selections p
def main : IO Unit := do
  IO.println "requests positions layers steps | nodes | wire selections | registers"
  for (q,l,n,t) in [(4,32,2,32),(4,32,2,100000),(4,32,80,32),(256,32,2,32),(4,1024,2,32),(4,32768,2,32),(4,131072,2,32),(256,131072,80,100000)] do
    let c : Config := {q := q-1, l := l-1, n := n-1, steps := t, budget := 8192, maxRunning := q, blocks := 1000, blockSize := 16, threshold := 0}
    let p := serve c
    IO.println s!"{q} {l} {n} {t} | {nodes p} | {selections p} | {q*(l*(n+1)+14) + l + 25}"
