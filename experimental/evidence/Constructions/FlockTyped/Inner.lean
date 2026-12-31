import constructions.FlockTyped.Inner

open Constructions.FlockTyped

def main : IO Unit := do
  -- Real dimensions and full verifier control flow. The constant hash
  -- isolates arithmetic and lengths from commitment security.
  let S : Constraints := ⟨14,11,by decide,fun _ => [],fun _ => [],0,[]⟩
  let n := padCount S + innerPadding
  let r : InnerResponse Nat Bool := ⟨0,0,0,false,List.replicate n 1⟩
  let c : InnerCoins Nat := ⟨0,[0,0,0],1,List.replicate innerQueries 0⟩
  let o : InnerOpenings Nat Bool := ⟨0,[],List.replicate innerQueries (n,0),
    List.replicate innerQueries [],List.replicate innerQueries (List.replicate (innerDepth (padCount S)) false)⟩
  let check := checkInner (S := S) (fun _ _ => false) (fun _ _ => false) (fun _ _ => false)
    0 (fun _ _ => false) (fun _ => 1) id false []
  let (es,ok) := check r c o
  unless ok && es.length == innerQueries + 1 && es.all (fun e => e.1 == e.2) do
    throw (IO.userError "inner verifier rejected the padded all-ones polynomial")
  for ys in [[],r.y.drop 1,1 :: r.y] do
    if (check { r with y := ys } c o).2 then throw (IO.userError "invalid Y length")
  if (check r c { o with columns := o.columns.drop 1 }).2 then throw (IO.userError "missing column")
  IO.println s!"Checked {es.length} inner equations and four malformed lengths."
