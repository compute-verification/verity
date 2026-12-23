import verity.protocols.Round

set_option autoImplicit false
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

/-- The outer argument proves check statement witness. Its prover can
    read both lists. Its verifier can read only the statement. -/
structure Concealed (I : Inputs) (p v : Party) (n : Nat) where
  rounds : Protocol I
  statement : List Nat
  witness : List Nat
  check : List Message → List Message → Bool

namespace Recursion

-- Each opening is two consecutive private messages, the reply and its coins.
abbrev Commit := Nat → Message → Message → Message

def reads (v : Party) (g : Protocol I) :=
  (g.filter (·.party == v)).flatMap (·.dependencies)

/-- Recover the inputs to the inner verdict. An unobserved local step
    has no opening and its placeholder is never read by the verifier. -/
def restore {S : Type 1} (isChallenge : S → Bool) (seen : Nat → Bool) (commit : Commit) :
    List S → Nat → Nat → List Message → List Message → Option (List Message)
  | [] => fun _ _ s w => if s.isEmpty && w.isEmpty then some [] else none
  | r :: rs => fun i k s w =>
    if !isChallenge r && !seen i then
      (restore isChallenge seen commit rs (i+1) k s w).map ([] :: ·)
    else match s with
      | [] => none
      | d :: rest =>
        if isChallenge r then (restore isChallenge seen commit rs (i+1) k rest w).map (d :: ·)
        else match w with
          | m :: coins :: openings =>
            if commit k m coins == d then
              (restore isChallenge seen commit rs (i+1) (k+1) rest openings).map (m :: ·)
            else none
          | _ => none

def openTranscript (v : Party) (g : Protocol I) (n : Nat) (commit : Commit)
    (publicData witness : List Message) : Option (List Message) := do
  guard (n ≤ publicData.length)
  let body ← restore (fun r : Round I => r.party == v) (reads v g).contains commit
    g.dropLast n 0 (publicData.drop n) witness
  return publicData.take n ++ body

def accepts (g : Protocol I) (xs : List Message) : Bool :=
  match g.getLast? with
  | some ⟨_,args,.none,f,_⟩ => (args.mapM (xs[·]?)).any fun ms => f () ms == some [true]
  | _ => false

def relation (v : Party) (g : Protocol I) (n : Nat) (commit : Commit)
    (publicData witness : List Message) : Bool :=
  (openTranscript v g n commit publicData witness).any (accepts g)

private def route (p v : Party) (body : Protocol I) (seen inputs : List Nat)
    (coins : Nat → I p Message) (commit : Commit) : Protocol I × List Nat × List Nat := Id.run do
  let mut actual := inputs.toArray
  let mut pending := inputs.reverse
  let mut witness : List Nat := []
  let mut statement := inputs.reverse
  let mut steps : Protocol I := []
  let mut next := inputs.length
  for r in body do
    let exposed := r.party == p && seen.contains actual.size
    if r.party == v then
      steps := {r with dependencies := pending.reverse} :: steps
      pending := [next]
    else
      steps := r.reindex (fun j => actual[j]!) :: steps
    actual := actual.push next
    if exposed then
      let k := witness.length / 2
      let sample : Round I := ⟨p,[next],.ask (coins k),fun bits _ => some bits,false⟩
      let send : Round I := ⟨p,[next,next+1],.none,fun _ xs =>
        match xs with
        | [m,bits] => some (commit k m bits)
        | _ => none,false⟩
      steps := send :: sample :: steps
      witness := (next+1) :: next :: witness
      next := next + 2
      pending := next :: pending
    if exposed || r.party == v then statement := next :: statement
    next := next + 1
  return (steps.reverse,statement.reverse,witness.reverse)

end Recursion

/-- Commit before releasing the next challenge. The randomness request
    is private to the prover, including for a padded reply. The n inputs
    are public. Put a private declaration in a prover reply instead. -/
def conceal (p v : Party) (g : Protocol I) {schedule : List (I v Message × Nat)}
    (_ : VerifierRounds g v schedule) (coins : Nat → I p Message)
    (commit : Recursion.Commit) (n := 0) : Except String (Concealed I p v n) := do
  unless p != v && g.valid n do throw "invalid inner protocol"
  let body := g.dropLast
  unless body.all (fun r => !r.output && (r.party == p || r.party == v))
    do throw "expected one two-party argument"
  let seen := Recursion.reads v g
  let inputs := List.range n
  unless inputs.all seen.contains do throw "unused statement input"
  let routed := Recursion.route p v body seen inputs coins commit
  return ⟨routed.1,routed.2.1,routed.2.2,Recursion.relation v g n commit⟩

abbrev Outer (I : Inputs) :=
  Nat → List Nat → List Nat → (List Message → List Message → Bool) → Protocol I

def Concealed.proof {p v : Party} {n : Nat} (a : Concealed I p v n) (outer : Outer I) :=
  outer (n + a.rounds.length) a.statement a.witness a.check

/-- Every outer step waits for the public statement, directly or via
    an earlier proof step. No opening goes directly to the verifier. -/
def Concealed.scoped {p v : Party} {n : Nat} (a : Concealed I p v n) (r : Round I) : Bool :=
  let next := n + a.rounds.length
  (r.party == p || r.party == v) &&
    (a.statement.isPrefixOf r.dependencies || r.dependencies.any (· >= next)) &&
    r.dependencies.all (fun i => i >= next || a.statement.contains i ||
      (r.party == p && a.witness.contains i))

/-- Give the outer proof the public relation, its inputs and the prover's
    openings. Require one final verifier verdict on this exact statement.
    The proof system still has to establish soundness and zero knowledge. -/
def recurse {p v : Party} {n : Nat} (a : Concealed I p v n)
    (argument : Outer I) :
    Except String (Protocol I) := do
  let next := n + a.rounds.length
  let tail := a.proof argument
  unless tail.valid next && tail.dropLast.all (fun r => !r.output) &&
    tail.getLast?.any (fun r => r.output && r.party == v && a.statement.isPrefixOf r.dependencies) &&
    tail.all a.scoped
    do throw "invalid outer argument"
  return a.rounds ++ tail

end Rounds
