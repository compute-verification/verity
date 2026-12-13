module

public import Spot.OneStageZkStatement

/-!
# One-stage v2: the members named once, and the wires into a member

Between `Spot/OneStageZkStatement.lean` and `Spot/OneStageZk.lean`, in the namespace `Spot.OneStageZk`: the members
naming each name once (`namesOnce`, at `portTwice`, which `Member.portsOnce` reads too), whether a wire of C's
wiring enters a member (`wireReaches`, at each range's base among its template's units, `localBases`), and each
member's roots with those of the rows C wires into it (`fieldRoots`).
-/

@[expose] public section

namespace Spot.OneStageZk

open Lean (Json)
open Flock (V)

/-- The first port of `ps` a later one names again, the two compared as strings; none where each is named once. -/
def portTwice : List String → Option String
  | [] => none
  | p :: ps => if p ∈ ps then some p else portTwice ps

/-- The refusal of members of which two are named `name` (`membersStructure`): the members' roots, slices and
statements are each keyed by a member's name. -/
def NAME_TWICE_WHY (name : String) : String :=
  s!"proofs: two members are named {name}: a member's roots, slice and statement are each read by its name"

/-- **The members `ms` name each name once**, compared as strings (`portTwice`); two of one name refuse by it
(`NAME_TWICE_WHY`). -/
def namesOnce (ms : Array Member) : V Unit :=
  match portTwice (ms.toList.map (·.name)) with
  | some n => throw (NAME_TWICE_WHY n)
  | none => pure ()

/-- Each range of `rs` (template, first unit, count) at its base among its template's own units: the counts of its
template's earlier ranges. -/
def localBases (rs : Array (String × Nat × Nat)) : Array Nat :=
  (rs.foldl (fun (acc : Array Nat × Std.HashMap String Nat) (t, _, c) =>
    (acc.1.push (acc.2.getD t 0), acc.2.insert t (acc.2.getD t 0 + c))) (#[], {})).1

/-- **The wire `w` enters the member `m`** over the ranges `rs` at their bases `lbase` (`localBases`): a range of
`w`'s reader holds `m`'s units, and `w`'s unit window, in its template's own units, meets `m`'s there. -/
def wireReaches (rs : Array (String × Nat × Nat)) (lbase : Array Nat) (m : Member) (w : Spot.Wires.Wire) : Bool :=
  (List.range rs.size).any fun j =>
    let (t, a, c) := rs[j]!
    let lo := lbase[j]! + (m.first - a)
    t == w.reader && decide (a ≤ m.first) && decide (m.first + m.count ≤ a + c) &&
      decide (lo < w.start + w.units / max w.cuts 1) && decide (w.start < lo + m.count)

/-- The refusal of a member's root of its own at a port C wires into it (`fieldRoots`): a crossing wire is committed
once, in its writer's output field's tree, and the reader's row opens that tree by path. -/
def OWN_ROOT_WHY (member port : String) : String :=
  s!"member {member}: port {port} is a row of in(S) (C wires it from another block's outputs), and the registration " ++
    "holds a root of its own for it: a crossing wire is committed once, in its writer's output field's tree"

/-- **The members' roots with their wired ports'**: each member's roots (`roots`), then, for each wire of the wiring
`W` whose reader units meet the member's (a wire's are its template's own count, so a range's are those of its
template's earlier ranges on), its writer's output field's tree among the window's trees `ft` (`fieldTreesOf`,
`fieldRootIn`), under each row the wire fills (`Wiring.rowsOf`: the port, or its row `<port>#<j>` where C cuts it,
the name the member's public file gives the row), the first wire's of each row. A wired row the member holds a root of
its own of is refused by name (`OWN_ROOT_WHY`). A reader's wired rows are references with paths into that tree; one
whose writer's field the record names no tree of gets none, so its member's public file naming it is refused by name
(`UNWIRED_WHY`). Its cost is the members' and the wires' numbers, each lookup among one template's fields. -/
def fieldRoots (W : Spot.Wires.Wiring) (rs : Array (String × Nat × Nat)) (ms : Array Member)
    (ft : Std.HashMap String (Array (String × Json))) (roots : Std.HashMap String (Array Json)) :
    V (Std.HashMap String (Array Json)) :=
  let lbase := localBases rs
  ms.foldlM (fun acc m => do
    let inRange := wireReaches rs lbase m
    let own := roots.getD m.name #[]
    if let some p := W.wires.findSome? fun w =>
        if inRange w then (W.rowsOf w).find? fun p => own.any (getD · "port" == Json.str p) else none then
      throw (OWN_ROOT_WHY m.name p)
    let mine := W.wires.foldl (fun (got : Array Json) w =>
      if !inRange w then got
      else (W.rowsOf w).foldl (fun (got : Array Json) p =>
        if got.any (getD · "port" == Json.str p) then got
        else match fieldRootIn ft w.writer w.out p with
          | some r => got.push r
          | none => got) got) own
    pure (acc.insert m.name mine)) roots

end Spot.OneStageZk
