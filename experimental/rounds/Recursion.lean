import rounds.Protocols

namespace Rounds
variable {I T : Inputs}

/-- The other inputs set release times. For a fixed random tape the
    issuer produces the same bits regardless of its private input and prior messages. -/
def ChallengesFromTape (g : Protocol I T) (v : Party) : Prop :=
  ∀ r ∈ g, r.party = v → r.output = false →
    ∀ x y t xs ys, r.function x t xs = r.function y t ys

/-- The outer argument receives the private reply indices, the public
    transcript indices and the predicate it must establish. The parent
    supplies the first n indices as part of the verifier's statement. -/
def hide (p v : Party) (g : Protocol I T) (_ : ChallengesFromTape g v)
    (commit : Nat → Message → Message)
    (argument : Nat → List Nat → List Nat →
      (I v → T v → List Message → List Message → Bool) → Protocol I T) (n := 0) :
    Except String (Protocol I T) := do
  unless p != v && Protocol.valid g n do throw "invalid inner protocol"
  let some decision := g.getLast? | throw "expected a final verdict"
  if hv : decision.party = v then
    let body := g.dropLast
    unless decision.output && body.all (fun r => !r.output && (r.party == p || r.party == v))
      do throw "expected one two-party argument"
    let reads := g.filter (·.party == v) |>.flatMap (·.inputs)
    let prefixIds := List.range n
    unless prefixIds.all reads.contains do throw "unused statement input"
    let mut actual := prefixIds.toArray
    let mut publicIds := actual
    let mut replies := []
    let mut transcript := prefixIds.reverse
    let mut steps := []
    let mut next := n
    for r in body do
      let ids := if r.party == v then publicIds else actual
      steps := r.reindex (fun j => ids[j]!) :: steps
      let exposed := r.party == p && reads.contains actual.size
      actual := actual.push next
      if exposed then
        let k := replies.length
        replies := next :: replies
        steps := ⟨p,[next],fun _ _ xs => xs.head?.map (commit k),false⟩ :: steps
        next := next + 1
      if exposed || r.party == v then transcript := next :: transcript
      publicIds := publicIds.push next
      next := next + 1
    let verify := fun (x : I v) (t : T v) (publicData witness : List Message) => Id.run do
      if publicData.length < n then return false
      let mut h : History := ((publicData.take n).map some).toArray
      let mut k := 0
      let mut j := n
      for r in body do
        if hr : r.party = v then
          -- Replay with the same tape, even if the decision ignores this challenge.
          let localRound := r.bind (hr.symm ▸ x) (hr.symm ▸ t)
          let some m := localRound.eval (fun i => h[i]?.join) | return false
          if publicData[j]? != some m then return false
          h := h.push (some m)
          j := j+1
        else if reads.contains h.size then
          let some m := witness[k]? | return false
          if publicData[j]? != some (commit k m) then return false
          h := h.push (some m)
          k := k+1
          j := j+1
        else
          h := h.push none
      return k == witness.length && j == publicData.length &&
        (decision.bind (hv.symm ▸ x) (hv.symm ▸ t)).eval (fun i => h[i]?.join) == some [true]
    let tail := argument next replies.reverse transcript.reverse verify
    unless Protocol.valid tail next && tail.outputs.length == 1 && tail.all (fun r =>
      (r.party == p || r.party == v) && (!r.output || r.party == v) &&
      r.inputs.all (fun i => i >= next || (r.party == p && replies.contains i) ||
        (r.party == v && transcript.contains i))) do throw "invalid outer argument"
    return steps.reverse ++ tail
  else throw "expected a verifier output"

end Rounds
