import verity.protocols.Round

namespace Rounds
variable {I : Inputs}

/-- The verifier's intermediate rounds forward exactly these requests in
    this order, with these widths. Its final bit uses no private input.
    Routing and the number of prover rounds are local to g. -/
def VerifierRounds (g : Protocol I) (v : Party) (schedule : List (I v Message × Nat)) : Prop :=
  let rounds := g.dropLast.filter (·.party == v)
  rounds.length = schedule.length ∧
  rounds = rounds.zipWith (fun r slot => challenge v r.dependencies slot) schedule ∧
  ∃ args check, g.getLast? = some (verdict v args check)

/-- The outer verifier chooses its additional inputs and how to check its
    proof. The inner check already has the verifier's actual transcript. -/
abbrev Finish (I : Inputs) :=
  List Nat → (List Message → (List Message → Bool) → Bool) → Round I

-- The privacy argument assumes perfect completeness of the inner protocol.
-- TODO: For imperfect completeness, determine when failures remain simulatable
-- even if a malicious auditor chooses challenges that make honest runs fail.
def hide (p v : Party) (g : Protocol I) {schedule : List (I v Message × Nat)}
    (_ : VerifierRounds g v schedule) (commit : Nat → Message → Message)
    (argument : Nat → List Nat → List Nat → Finish I → Protocol I) (n := 0) :
    Except String (Protocol I) := do
  unless p != v && g.valid n do throw "invalid inner protocol"
  let some decision := g.getLast? | throw "expected a final verdict"
  if decision.party == v then
    let body := g.dropLast
    unless decision.output && body.all (fun r => !r.output && (r.party == p || r.party == v))
      do throw "expected one two-party argument"
    let reads := g.filter (·.party == v) |>.flatMap (·.dependencies)
    let prefixIds := List.range n
    unless prefixIds.all reads.contains do throw "unused statement input"
    let mut actual := prefixIds.toArray
    let mut pending := prefixIds.reverse
    let mut replies : List Nat := []
    let mut transcript := prefixIds.reverse
    let mut steps : Protocol I := []
    let mut next := n
    for r in body do
      -- A challenge ignores its arguments. Make it wait for the previous
      -- challenge and every commitment since then, even when the original
      -- verifier first consulted a reply at the final decision.
      if r.party == v then
        steps := {r with dependencies := pending.reverse} :: steps
        pending := [next]
      else
        steps := r.reindex (fun j => actual[j]!) :: steps
      let exposed := r.party == p && reads.contains actual.size
      actual := actual.push next
      if exposed then
        let k := replies.length
        replies := next :: replies
        steps := ⟨p,[next],.none,fun _ xs => xs.head?.map (commit k),false⟩ :: steps
        next := next + 1
        pending := next :: pending
      if exposed || r.party == v then transcript := next :: transcript
      next := next + 1
    let verify := fun (x : decision.α) (publicData witness : List Message) => Id.run do
      let mut h : History := ((publicData.take n).map some).toArray
      let mut k := 0
      let mut j := n
      for r in body do
        if r.party == v then
          h := h.push publicData[j]?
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
        decision.eval x (fun i => h[i]?.join) == some [true]
    let statement := transcript.reverse
    let finish : Finish I := fun extra check =>
      { decision with
        dependencies := statement ++ extra
        function := fun x xs =>
          some [check (xs.drop statement.length) (verify x (xs.take statement.length))] }
    let tail := argument next replies.reverse statement finish
    unless tail.valid next && tail.outputs.length == 1 && tail.all (fun r =>
      (r.party == p || r.party == v) && (!r.output || (r.party == v && statement.isPrefixOf r.dependencies)) &&
      r.dependencies.all (fun i => i >= next || (r.party == p && replies.contains i) ||
        (r.party == v && statement.contains i))) do throw "invalid outer argument"
    return steps.reverse ++ tail
  else throw "expected a verifier output"

end Rounds
