import rounds.Recursion

namespace Rounds.Examples
abbrev Data : Inputs := fun _ => Message
abbrev Coin : Inputs := fun _ => Bool
abbrev BitProtocol := Protocol Data Coin
private def empty : ∀ p, Data p := fun _ => []

private def copy (p : Party) (i : Nat) : Round (Computation Data Coin) :=
  ⟨p, [i], fun _ _ xs => xs.head?, true⟩

private def branch (p : Party) : BitProtocol :=
  [challenge p [] List.singleton, copy "V" 0]

-- A shorter child finishes first. Local inputs follow their original producers.
#guard
  let other : BitProtocol := [challenge "B" [] List.singleton, {(copy "B" 0) with output := false}, copy "V" 1]
  (interleave [branch "A",other]).toOption.any fun g =>
    g.map (·.inputs) == [[],[],[0],[1],[3]] && g.outputs == [2,4] &&
    (g.conjunction "V").toOption.any fun q =>
      q.outputs == [5] && (q.results empty (· == "A")).toOption == some [some [false]]

-- Receiving a message the function ignores still fixes the time of disclosure.
private def prior : BitProtocol :=
  [⟨"P",[],fun x _ _ => some x,false⟩,challenge "V" [0] List.singleton,copy "V" 1]
#guard (prior.project "V" [] false).map (fun (r,i) => (i,r.inputs)) == [(1,[0]),(2,[1])]
#guard !(interleave [prior, [copy "P" 0]]).toOption.isSome
#guard !Protocol.valid [copy "P" 1, challenge "V" [] List.singleton]
#guard !(prior.connect 2 [copy "P" 0]).toOption.isSome
#guard !(prior.conjunction "A").toOption.isSome
#guard !(period "V" (source "P" id) (fun _ _ => true) [copy "V" 0] [[]]).toOption.isSome

-- Duplicating the same code duplicates its *choice* of tape.
#guard
  (interleave [branch "P",branch "P"]).toOption.any fun g =>
    (g.results empty (fun _ => true)).toOption == some [some [true],some [true]]

-- A parent can share the private input and select different coins.
private def usingCoin (g : BitProtocol) (select : Bool × Bool → Bool) :
    Protocol Data (fun _ => Bool × Bool) :=
  g.precompose (fun _ => id) (fun _ => select)

#guard
  let a := usingCoin (branch "P") Prod.fst
  let b := usingCoin (branch "P") Prod.snd
  (interleave [a,b]).toOption.any fun g =>
    [false,true].all fun x => [false,true].all fun y =>
      (g.results empty (fun _ => (x,y))).toOption == some [some [x],some [y]]

-- Both prover rounds can use the same private coin. The verifier's
-- two challenges come from its own tape. Use transparent messages here.
private def randomized : Protocol Data (fun _ => Bool × Bool) :=
  pouw "P" "V" (fun t => [t.1]) (fun t => [t.2])
    (fun x t _ => some (t.1 :: x))
    (fun x t _ _ => some (t.1 :: x))
    (fun _ xs => xs[2]? == xs[4]?)

#guard
  ((source "P" id).connect 1 randomized).toOption.any fun g =>
    [false,true].all fun c => [false,true].all fun s => [false,true].all fun q =>
      let x := fun (p : Party) => [p == "P"]
      let t := fun (p : Party) => if p == "P" then (c,false) else (s,q)
      (g.run x t).toOption ==
        some #[some [true],some [s],some [c,true],some [q],some [c,true],some [true]]

private def aborting : BitProtocol :=
  [⟨"P",[],fun _ _ _ => none,false⟩,challenge "V" [0] List.singleton,copy "V" 1]
#guard
  (interleave [aborting, branch "A"]).toOption.any fun g =>
    (g.conjunction "V").toOption.any fun q =>
      (q.run empty (fun _ => false)).toOption == some #[none,some [false],none,some [false],none,none]

-- Wire an earlier output into the next period, or retain two independent outputs.
#guard
  let next : BitProtocol := [copy "P" 0,copy "V" 1]
  (prior.connect 1 next).toOption.any fun q =>
    q.outputs == [3,4] && q.map (·.inputs) == [[],[0],[1],[2],[3]] &&
    ((usingCoin prior Prod.fst).followedBy (usingCoin prior Prod.snd)).toOption.any fun g =>
      g.outputs == [2,5] && (g.results empty (fun _ => (false,true))).toOption ==
        some [some [false],some [true]]

-- The verifier checks the transcript against its own tape. The prover
-- receives its private guess alone.
private def predict : BitProtocol :=
  [⟨"P",[],fun x _ _ => some x,false⟩,
   ⟨"V",[0,1],fun _ t xs => some [xs == [[t],[t]]],true⟩]
private def guess : BitProtocol := challenge "V" [] List.singleton :: predict

-- Both orders preserve the guess function's empty input list. In only one
-- order has another invocation already given the bit to the same party.
#guard
  let compare := fun (early : Bool) =>
    let reveal : BitProtocol := [copy "P" 0]
    let children := if early then [reveal,predict] else [predict,reveal]
    (interleave children 1).toOption.any fun g =>
      ((source "V" id).connect 1 g).toOption.any fun q =>
        let i := if early then 2 else 1
        q[i]?.any (fun r => r.inputs.isEmpty) && (q.known "P" i).contains 0 == early
  compare true && compare false

#guard
  let later : BitProtocol := guess ++ [copy "P" 0]
  !(later.known "P" 2).contains 0 && (later.known "V" 2).contains 1 &&
    (later.known "P" 3).contains 0

/-- Test argument only. Explicitly disclose every opening. -/
def disclose {I T : Inputs} (p v : Party) (next : Nat) (raw transcript : List Nat)
    (check : I v → T v → List Message → List Message → Bool) : Protocol I T :=
  let reveal := fun i => (⟨p,[i],fun _ _ xs => xs.head?,false⟩ : Round (Computation I T))
  raw.map reveal ++
    [⟨v,transcript ++ List.range' next raw.length,fun x t xs =>
      some [check x t (xs.take transcript.length) (xs.drop transcript.length)],true⟩]

private theorem fromTape : ChallengesFromTape guess "V" := by
  simp [ChallengesFromTape,guess,predict,challenge]

-- Ignoring earlier messages is insufficient if V sends its private input.
private def privateReply : Round (Computation Data Coin) := ⟨"V",[],fun x _ _ => some x,false⟩
example : ¬ChallengesFromTape [privateReply] "V" := by
  intro h
  have bad := h privateReply (by simp) rfl rfl [] [true] false [] []
  contradiction

private def commit (i : Nat) (m : Message) := (i == 0) :: m

#guard
  (hide "P" "V" guess fromTape commit (disclose "P" "V")).toOption.any fun g =>
    (g.project "V" [] false).map (fun (r,_) => r.inputs) == [[],[0,2,3]] &&
    [true,false].all fun a => [true,false].all fun b =>
      let x : ∀ p, Data p := fun p => if p == "P" then [b] else []
      let t : ∀ p, Coin p := fun p => p == "V" && a
      (g.results x t).toOption == some [some [a == b]] &&
        (guess.results x t).toOption == (g.results x t).toOption

-- The outer verifier cannot read the private reply in place of its commitment.
#guard !(hide "P" "V" guess fromTape commit (fun _ raw _ _ =>
    [test "V" raw fun _ _ => true])).toOption.isSome

-- Inner and outer challenges use different parts of one verifier tape.
-- The inner verifier only checks the echo, without consulting its tape.
private abbrev PairTape : Inputs := fun _ => Bool × Bool
private def inner : Protocol Data PairTape :=
  usingCoin [challenge "V" [] List.singleton,
    ⟨"P",[0],fun _ _ xs => xs.head?,false⟩,
    test "V" [0,1] fun _ xs => xs[0]? == xs[1]?] Prod.fst

private theorem innerFromTape : ChallengesFromTape inner "V" := by
  simp [ChallengesFromTape,inner,usingCoin,Protocol.precompose,challenge,test]

-- Test argument. Disclose the opening with an echo of the outer bit.
-- Switching replay to the outer bit must fail whenever the bits differ.
private def nested (swap : Bool) :=
  hide "P" "V" inner innerFromTape commit fun next raw transcript check =>
    [challenge "V" transcript (fun t => [t.2]),
     ⟨"P",raw ++ [next],fun _ _ xs => some xs.flatten,false⟩,
     ⟨"V",transcript ++ [next+1],fun x t xs =>
       let replay := if swap then (t.2,t.1) else t
       match xs with
       | [c,m,[a,b]] => some [b == t.2 && check x replay [c,m] [[a]]]
       | _ => none,true⟩]

#guard
  [true,false].all fun a => [true,false].all fun b => [true,false].all fun swap =>
    (nested swap).toOption.any fun g =>
      let t : ∀ p, PairTape p := fun p => if p == "V" then (a,b) else (false,false)
      let expected := #[some [a],some [a],some [true,a],some [b],some [a,b],some [!swap || a == b]]
      (g.run empty t).toOption == some expected &&
        g.known "P" 1 == [0] && g.known "P" 4 == [0,1,2,3]

end Rounds.Examples
