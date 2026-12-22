import rounds.Round

namespace Rounds
variable {I T : Inputs}

/-- Interleave children in turn, retaining each child's order. Only the
    first n inputs are shared. Validate *before* assigning new indices. -/
def interleave (children : List (Protocol I T)) (n := 0) : Except String (Protocol I T) := do
  unless children.all (fun g => Protocol.valid g n) do throw "invalid child inputs"
  let mut ids := (children.map fun _ => (List.range n).toArray).toArray
  let mut result := []
  let mut next := n
  let lists := children.map List.toArray
  for i in [:lists.foldl (fun m g => max m g.size) 0] do
    for g in lists, j in [:lists.length] do
      if let some r := g[i]? then
        let localIds := ids[j]!
        result := r.reindex (fun k => localIds[k]!) :: result
        ids := ids.set! j (localIds.push next)
        next := next + 1
  return result.reverse

namespace Protocol

/-- Select the child's private input and tape from the same party in
    the parent. The selections are independent of message indices. -/
def precompose {J U : Inputs} (g : Protocol I T)
    (input : ∀ p, J p → I p) (tape : ∀ p, U p → T p) : Protocol J U :=
  g.map fun r => ⟨r.party, r.inputs,
    fun x t => r.function (input r.party x) (tape r.party t), r.output⟩

theorem run_precompose {J U : Inputs} (g : Protocol I T)
    (input : ∀ p, J p → I p) (tape : ∀ p, U p → T p) (x : ∀ p, J p) (t : ∀ p, U p) :
    (g.precompose input tape).run x t = g.run (fun p => input p (x p)) (fun p => tape p (t p)) := by
  simp only [run, precompose, List.map_map]
  rfl

/-- The same law holds for each party in isolation. -/
theorem project_precompose {J U : Inputs} (g : Protocol I T) (input : ∀ p, J p → I p)
    (tape : ∀ p, U p → T p) (p : Party) (x : J p) (t : U p) :
    (g.precompose input tape).project p x t = g.project p (input p x) (tape p t) := by
  simp only [Protocol.project,Protocol.precompose,List.zipIdx_map,List.filterMap_map]
  congr 1
  funext ⟨r,i⟩
  simp only [Function.comp_apply, Prod.map, id_eq]
  by_cases h : r.party = p
  · subst p
    simp [Round.bind]
  · simp [h]

private def unmark (g : Protocol I T) : Protocol I T :=
  g.map fun r => {r with output := false}

/-- Plug the labelled outputs of a into the first n inputs of b, in order. -/
def connect (a : Protocol I T) (n : Nat) (b : Protocol I T) : Except String (Protocol I T) := do
  let ids := a.outputs.toArray
  unless Protocol.valid a && Protocol.valid b n && ids.size == n do throw "incompatible inputs"
  let offset := a.length - n
  let place := fun i => if h : i < ids.size then ids[i] else i + offset
  return a.unmark ++ b.map (·.reindex place)

/-- Leave n parent inputs unused. -/
def under (g : Protocol I T) (n : Nat) : Protocol I T :=
  g.map (·.reindex (· + n))

/-- Two periods, each retaining its own outputs. -/
def followedBy (a b : Protocol I T) : Except String (Protocol I T) := do
  unless Protocol.valid a && Protocol.valid b do throw "invalid period"
  return a ++ b.under a.length

private def andBits (xs : List Message) : Option Message := do
  let bits ← xs.mapM fun | [b] => some b | _ => none
  return [bits.all id]

/-- Combining another party's outputs would release them. Such a
    disclosure must be explicit in the parent. -/
def conjunction (g : Protocol I T) (v : Party) : Except String (Protocol I T) := do
  unless Protocol.valid g && !g.outputs.isEmpty do throw "expected verdicts"
  unless g.all (fun r => !r.output || r.party == v) do throw "private output"
  return g.unmark ++ [⟨v, g.outputs, fun _ _ => andBits, true⟩]

end Protocol
end Rounds
