import rounds.Recursion

namespace Rounds.Examples
abbrev Tape : Inputs := fun _ => Message
abbrev BitProtocol := Protocol Tape

private def copy (p : Party) (i : Nat) : Round Tape :=
  ⟨p, [i], fun _ xs => xs.head?, true⟩

private def branch (p : Party) : BitProtocol :=
  [challenge p [] id, copy "V" 0]

-- A shorter child finishes first. Local inputs follow their original producers.
#guard
  let other : BitProtocol := [challenge "B" [] id, challenge "B" [0] id, copy "V" 1]
  (interleave [branch "A",other]).toOption.any fun g =>
    g.map (·.inputs) == [[],[],[0],[1],[3]] && g.outputs == [2,4] &&
    (g.conjunction "V").toOption.any fun q =>
      q.outputs == [5] && (q.results fun p _ => [p == "A"]).toOption == some [some [false]]

-- Receiving a message the function ignores still fixes the time of disclosure.
private def prior : BitProtocol :=
  [⟨"P",[],fun x _ => some x,false⟩,challenge "V" [0] id,copy "V" 1]
#guard (prior.project "V").map (fun (r,i) => (i,r.inputs)) == [(1,[0]),(2,[1])]
#guard !(interleave [prior, [copy "P" 0]]).toOption.isSome
#guard !Protocol.valid (I := Tape) [copy "P" 1, challenge "V" [] id]
#guard !(prior.connect 2 [copy "P" 0]).toOption.isSome
#guard !(prior.conjunction "A").toOption.isSome
#guard !(period (I := Tape) "V" (source "P" id) (fun _ _ => true) [copy "V" 0] [[]]).toOption.isSome

-- Equal functions at different indices can receive independent private bits.
#guard
  (interleave [branch "P",branch "P"]).toOption.any fun g =>
    (g.results fun _ i => [i == 0]).toOption == some [some [true],some [false]]

private def aborting : BitProtocol :=
  [⟨"P",[],fun _ _ => none,false⟩,challenge "V" [0] id,copy "V" 1]
#guard
  (interleave [aborting, branch "A"]).toOption.any fun g =>
    (g.conjunction "V").toOption.any fun q =>
      (q.run fun _ _ => [false]).toOption == some #[none,some [false],none,some [false],none,none]

-- Wire an earlier output into the next period, or retain two independent outputs.
#guard
  let next : BitProtocol := [copy "P" 0,copy "V" 1]
  (prior.connect 1 next).toOption.any fun q =>
    q.outputs == [3,4] && q.map (·.inputs) == [[],[0],[1],[2],[3]] &&
    (prior.followedBy prior).toOption.any fun g =>
      g.outputs == [2,5] && (g.results fun _ i => [i > 2]).toOption == some [some [false],some [true]]

-- V chooses a bit first. P can guess before learning it.
private def predict : BitProtocol :=
  [⟨"P",[],fun x _ => some x,false⟩, test "V" [0,1] fun _ xs => xs[0]? == xs[1]?]
private def guess : BitProtocol := challenge "V" [] id :: predict

-- Both orders preserve the guess function's empty input list. In only one
-- order has another invocation already given the bit to the same party.
#guard
  let compare := fun (early : Bool) =>
    let reveal : BitProtocol := [copy "P" 0]
    let children := if early then [reveal,predict] else [predict,reveal]
    (interleave children 1).toOption.any fun g =>
      ((source (I := Tape) "V" id).connect 1 g).toOption.any fun q =>
        let i := if early then 2 else 1
        q[i]?.any (fun r => r.inputs.isEmpty) && (q.known "P" i).contains 0 == early
  compare true && compare false

-- Even if P can defer its choice until V receives the guess, this order
-- keeps the bit private through the comparison. A local calculation alone
-- does not give V evidence that P fixed its answer.
#guard
  let later : BitProtocol := guess ++ [copy "P" 0]
  !(later.known "P" 2).contains 0 && (later.known "V" 2).contains 1 &&
    (later.known "P" 3).contains 0

/-- Test argument only. Explicitly disclose every opening. -/
def disclose {I : Inputs} (p v : Party) (next : Nat) (raw transcript : List Nat)
    (check : I v → List Message → List Message → Bool) : Protocol I :=
  let reveal := fun i => (⟨p,[i],fun _ xs => xs.head?,false⟩ : Round I)
  raw.map reveal ++
    [test v (transcript ++ List.range' next raw.length) fun x xs =>
      check x (xs.take transcript.length) (xs.drop transcript.length)]

private theorem independent : ChallengesIgnoreContents guess "V" := by
  simp [ChallengesIgnoreContents,guess,predict,challenge,test]

private def commit (i : Nat) (m : Message) := (i == 0) :: m

#guard
  (hide "P" "V" guess independent commit (disclose "P" "V")).toOption.any fun g =>
    (g.project "V").map (fun (r,_) => r.inputs) == [[],[0,2,3]] &&
    [true,false].all fun a => [true,false].all fun b =>
      let data : Supply Tape := fun p _ => [if p == "V" then a else b]
      (g.results data).toOption == some [some [a == b]] &&
        (guess.results data).toOption == (g.results data).toOption

-- The outer verifier cannot read the private reply in place of its commitment.
#guard !(hide "P" "V" guess independent commit (fun _ raw _ _ =>
    [test "V" raw fun _ _ => true])).toOption.isSome

end Rounds.Examples
