import verity.protocols.Round

namespace Rounds
variable {I : Inputs}

/-- One turn per child, skipping finished children. -/
private def weave {α} (children : List (List α)) : List α := Id.run do
  let lists := children.map List.toArray
  let mut result := []
  for i in [:lists.foldl (fun m g => max m g.size) 0] do
    for g in lists do
      if let some x := g[i]? then result := x :: result
  return result.reverse

/-- Each child keeps its order. Only the first n messages are shared.
    Validate references before assigning new indices. -/
def interleave (children : List (Protocol I)) (n := 0) : Except String (Protocol I) := do
  unless children.all (fun g => g.valid n) do throw "invalid child inputs"
  let mut ids := (children.map fun _ => (List.range n).toArray).toArray
  let mut result := []
  let indexed := children.zipIdx.map fun (g,j) => g.map (fun r => (j,r))
  for ((j,r),next) in (weave indexed).zipIdx n do
    let localIds := ids[j]!
    result := r.reindex (fun k => localIds[k]!) :: result
    ids := ids.set! j (localIds.push next)
  return result.reverse

namespace Protocol

def unmark (g : Protocol I) : Protocol I :=
  g.map fun r => {r with output := false}

/-- Plug the labelled outputs of a into the first n inputs of b, in order. -/
def connect (a : Protocol I) (n : Nat) (b : Protocol I) : Except String (Protocol I) := do
  let ids := a.outputs.toArray
  unless a.valid && b.valid n && ids.size == n do throw "incompatible inputs"
  let offset := a.length - n
  let place := fun i => if h : i < ids.size then ids[i] else i + offset
  return a.unmark ++ b.map (·.reindex place)

/-- Leave n parent inputs unused. -/
def under (g : Protocol I) (n : Nat) : Protocol I :=
  g.map (·.reindex (· + n))

/-- Two periods, each retaining its own outputs. -/
def followedBy (a b : Protocol I) : Except String (Protocol I) := do
  unless a.valid && b.valid do throw "invalid period"
  return a ++ b.under a.length

/-- Every result must be exactly one bit. -/
def andBits (xs : List Message) : Option Message :=
  if xs.all (fun x => x.length == 1) then some [!xs.isEmpty && xs.all (· == [true])] else none

def allOf (v : Party) (ids : List Nat) : Round I :=
  ⟨v,ids,.none,fun _ => andBits,true⟩

/-- Combining another party's outputs would release them. Such a
    disclosure must be explicit in the parent. In an open protocol,
    the first n indices belong to the parent. -/
def conjunction (g : Protocol I) (v : Party) (n := 0) : Except String (Protocol I) := do
  unless g.valid n && !g.outputs.isEmpty do throw "expected verdicts"
  unless g.all (fun r => !r.output || r.party == v) do throw "private output"
  return g.unmark ++ [allOf v (g.outputs.map (n + ·))]

end Protocol
end Rounds
