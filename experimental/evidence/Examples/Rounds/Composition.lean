import verity.protocols.Verity
import verity.protocols.proof.Recursion
import verity.protocols.proof.SPOT
import verity.protocols.accounting.compute.PoUW
import verity.runtime.Runtime

namespace Rounds.Examples
inductive Data (p : Party) : Type → Type where
  | bit : Data p Message

-- Consume one test value per reached request. Static requests can repeat.
private def nextBit : Provider Data (StateT (List Message) (Except String)) :=
  fun {_ _} req => match req with
    | .bit => do
      let x :: xs ← get | throw "missing bit"
      set xs
      return some x

abbrev BitProtocol := Protocol Data

private def run (g : BitProtocol) (bits : List Message) :=
  ((g.run nextBit).run bits).toOption.bind fun (h,rest) =>
    if rest.isEmpty then some h else none

private def results (g : BitProtocol) (bits : List Message) :=
  (run g bits).map fun h => g.outputs.map (fun i => h[i]?.join)

private def copy (p : Party) (i : Nat) : Round Data :=
  ⟨p,[i],.none,fun _ xs => xs.head?,true⟩

private def branch (p : Party) : BitProtocol :=
  [challenge p [] (.bit,1), copy "V" 0]

-- Interleaving renumbers messages, including those of unequal length children.
#guard
  let other : BitProtocol := [challenge "B" [] (.bit,1), {copy "B" 0 with output := false}, copy "V" 1]
  (interleave [branch "A",other]).toOption.any fun g =>
    g.map (·.dependencies) == [[],[],[0],[1],[3]] && g.outputs == [2,4] &&
    (g.conjunction "V").toOption.any fun q =>
      q.outputs == [5] && results q [[true],[false]] == some [some [false]]

-- A missing input aborts that branch only. Its descendants do not
-- consult the provider, and another party can finish.
private def available : Provider Data (Except String) :=
  fun {p _} request => match request with
    | .bit => pure (if p == "A" then none else some [true])

#guard
  (interleave [branch "A",branch "B"]).toOption.any fun g =>
    (g.results available).toOption == some [none,some [true]]

private def prior : BitProtocol :=
  [⟨"P",[],.ask .bit,fun x _ => some x,false⟩,challenge "V" [0] (.bit,1),copy "V" 1]
#guard (prior.project "V").map (fun (r,i) => (i,r.dependencies)) == [(1,[0]),(2,[1])]
#guard !(interleave [prior, [copy "P" 0]]).toOption.isSome
#guard !Protocol.valid [copy "P" 1,challenge "V" [] (.bit,1)]
#guard !(prior.connect 2 [copy "P" 0]).toOption.isSome
#guard !(prior.conjunction "A").toOption.isSome
#guard !(period "V" (source "P" .bit id) (fun _ => true) [copy "V" 0] [[]]).toOption.isSome
#guard !(run prior []).isSome
#guard !(run prior [[],[],[]]).isSome

-- The same code accepts distinct inputs or a repeated value.
#guard
  (interleave [branch "P",branch "P"]).toOption.any fun g =>
    [false,true].all fun a => [false,true].all fun b =>
      results g [[a],[b]] == some [some [a],some [b]]

-- Supply the same private bit again for opening. An inconsistent opening
-- changes the verdict even though both rounds ran normally.
private def work : BitProtocol :=
  pouw "P" "V" .bit (.bit,1) (.bit,1) (fun x _ => some x) (fun x _ _ => some x)
    (fun xs => xs[2]? == xs[4]?)

#guard
  ((source "P" .bit id).connect 1 work).toOption.any fun g =>
    [false,true].all fun c => [false,true].all fun d =>
      run g [[],[true],[c],[false],[d]] == some #[some [],some [true],some [c],some [false],some [d],some [c == d]]

-- An abort blocks descendants. The same party's next independent round
-- still gets its own input.
#guard
  let g : BitProtocol := [⟨"P",[],.none,fun _ _ => none,false⟩,challenge "V" [0] (.bit,1),
    challenge "V" [] (.bit,1),copy "V" 1,copy "V" 2]
  results g [[true]] == some [none,some [true]] &&
    (g.conjunction "V").toOption.any fun q =>
      results q [[true]] == some [none]

#guard
  let next : BitProtocol := [copy "P" 0,copy "V" 1]
  (prior.connect 1 next).toOption.any fun q =>
    q.outputs == [3,4] && q.map (·.dependencies) == [[],[0],[1],[2],[3]] &&
    (prior.followedBy prior).toOption.any fun g =>
      g.outputs == [2,5] && results g [[],[false],[],[true]] == some [some [false],some [true]]

private def predict : BitProtocol :=
  [⟨"P",[],.ask .bit,fun x _ => some x,false⟩,verdict "V" [0,1] fun xs => xs[0]? == xs[1]?]
private def guess : BitProtocol := challenge "V" [] (.bit,1) :: predict

-- A second child can give P the answer before its guess.
#guard
  let compare := fun (early : Bool) =>
    let reveal : BitProtocol := [copy "P" 0]
    let children := if early then [reveal,predict] else [predict,reveal]
    (interleave children 1).toOption.any fun g =>
      ((source "V" .bit id).connect 1 g).toOption.any fun q =>
        let i := if early then 2 else 1
        q[i]?.any (fun r => r.dependencies.isEmpty) && (q.known "P" i).contains 0 == early
  compare true && compare false

#guard
  let later : BitProtocol := guess ++ [copy "P" 0]
  !(later.known "P" 2).contains 0 && (later.known "V" 2).contains 1 &&
    (later.known "P" 3).contains 0

/-- Test argument only. Explicitly disclose every opening. -/
def disclose {I : Inputs} (p : Party) (next : Nat) (raw _ : List Nat)
    (finish : Finish I) : Protocol I :=
  let reveal := fun i => (⟨p,[i],.none,fun _ xs => xs.head?,false⟩ : Round I)
  raw.map reveal ++ [finish (List.range' next raw.length) fun xs check => check xs]

private theorem issued : VerifierRounds guess "V" [(.bit,1)] :=
  ⟨rfl,rfl,_,_,rfl⟩

-- Width is checked before a dependent round can use the message.
#guard run guess [[true,false]] == none
#guard run guess [[true,false],[true]] == some #[none,some [true],none]

-- A final bit computed from private verifier data cannot be replayed.
example : ¬VerifierRounds [⟨"V",[],.ask Data.bit,fun b _ => some [b.isEmpty],true⟩] "V" [] := by
  intro ok
  obtain ⟨_,_,bad⟩ := ok.2.2
  let asks : Round Data → Bool
    | ⟨_,_,.ask _,_,_⟩ => true
    | _ => false
  have same := congrArg (Option.map asks) bad
  exact (by decide : some true ≠ some false) same

private def commit (i : Nat) (m : Message) := (i == 0) :: m

#guard
  (hide "P" "V" guess issued commit (disclose "P")).toOption.any fun g =>
    (g.project "V").map (fun (r,_) => r.dependencies) == [[],[0,2,3]] &&
    [true,false].all fun a => [true,false].all fun b =>
      results g [[a],[b]] == some [some [a == b]] &&
        results guess [[a],[b]] == results g [[a],[b]]

#guard !(hide "P" "V" guess issued commit (fun _ raw _ finish =>
    [finish raw fun xs check => check xs])).toOption.isSome

-- The second SPOT challenge selects the statement. In the variable
-- case child 1 also requires a challenge and a reply after the first reply.
private def sampled (extra : Bool) : BitProtocol :=
  let reply := fun ids => (⟨"P",ids,.ask .bit,fun x _ => some x,false⟩ : Round Data)
  reply [] :: spot "P" "V" .bit (.bit,1) (.bit,1) (fun x _ => some x) fun n samples prior =>
    let body := [reply samples] ++
      if extra then [challenge "V" [n] (.bit,1),reply (samples ++ [n+1])] else []
    continueWith "V" n prior body fun
      | [d,_,m,[b]] =>
        if extra && b then some (3,fun xs => xs[0]? == some m && xs[1]? == xs[2]?)
        else some (1,fun xs => xs == [if b then m else d])
      | _ => none

#guard
  let first := [[false],[true],[true],[false],[false]]
  let second := [[false],[true],[true],[true],[true]]
  let g := sampled true
  have issued : VerifierRounds g "V" [(.bit,1),(.bit,1),(.bit,1)] := ⟨rfl,rfl,_,_,rfl⟩
  (hide "P" "V" g issued commit (disclose "P")).toOption.any fun wrapped =>
    let yes := some [some [true]]
    let no := some [some [false]]
    results (sampled false) first == yes && results (sampled false) second == yes &&
      [g,wrapped].all fun p =>
        results p (first ++ [[true],[]]) == yes && results p (second ++ [[true],[true]]) == yes &&
        results p (first ++ [[true],[true]]) == no && results p (second ++ [[true],[]]) == no &&
        results p (second ++ [[false],[true]]) == no

-- Selecting more rounds than the public body supplies fails even when
-- the requested check would return one on the truncated transcript.
#guard results (continueWith "V" 0 [] [] (fun _ => some (1,fun _ => true))) [] == some [some [false]]

-- A body message precedes the verdict, but cannot select its own check.
#guard
  let body := (source "P" Data.bit id).unmark
  let g := continueWith "V" 0 [0] body (fun _ => some (1,fun _ => true))
  g.valid && results g [[true]] == some [some [false]]

-- An outer verdict cannot omit the original transcript.
#guard !(hide "P" "V" guess issued commit (fun _ _ _ _ =>
    [verdict "V" [] fun _ => true])).toOption.isSome

-- The verdict is the first reader of both replies. Recursion must
-- nevertheless receive both commitments before issuing the first bit.
private def twoReplies : BitProtocol :=
  [⟨"P",[],.ask .bit,fun x _ => some x,false⟩,
   ⟨"P",[],.ask .bit,fun x _ => some x,false⟩,
   challenge "V" [] (.bit,1), challenge "V" [] (.bit,1),
   verdict "V" [0,1,2,3] fun xs => xs.take 2 == xs.drop 2]

private theorem ordered : VerifierRounds twoReplies "V" [(.bit,1),(.bit,1)] :=
  ⟨rfl,rfl,_,_,rfl⟩

#guard (hide "P" "V" twoReplies ordered commit (disclose "P")).toOption.any fun g =>
  ((g.project "V").take 2).map (fun (r,_) => r.dependencies) == [[1,3],[4]]

-- Packing two guesses changes the number of commitments visible before
-- the first challenge, even though both challenge schedules are identical.
private def packedReply : BitProtocol :=
  [⟨"P",[],.ask .bit,fun x _ => some x,false⟩,
   challenge "V" [] (.bit,1), challenge "V" [] (.bit,1),
   verdict "V" [0,1,2] fun xs => xs.head? == some xs.tail.flatten]

private theorem packedIssued : VerifierRounds packedReply "V" [(.bit,1),(.bit,1)] :=
  ⟨rfl,rfl,_,_,rfl⟩

#guard
  let firstReads := fun (g : BitProtocol) => (g.project "V").head?.map fun (r,_) => r.dependencies.length
  (hide "P" "V" packedReply packedIssued commit (disclose "P")).toOption.map firstReads == some (some 1) &&
  (hide "P" "V" twoReplies ordered commit (disclose "P")).toOption.map firstReads == some (some 2)

-- Abort at the second commitment. Neither challenge consumes a bit.
#guard (hide "P" "V" twoReplies ordered commit (disclose "P")).toOption.any fun g =>
  let broken := g.modify 3 (fun r => {r with function := fun _ _ => none})
  (run broken [[true],[false]]).any fun h => h[4]? == some none && h[5]? == some none

-- The inner proof uses the issued bit. A second challenge arrives later.
private def inner : BitProtocol :=
  [challenge "V" [] (.bit,1), ⟨"P",[0],.none,fun _ xs => xs.head?,false⟩,
    verdict "V" [0,1] fun xs => xs[0]? == xs[1]?]

private theorem innerIssued : VerifierRounds inner "V" [(.bit,1)] :=
  ⟨rfl,rfl,_,_,rfl⟩

private def nested (swap : Bool) :=
  hide "P" "V" inner innerIssued commit fun next raw transcript finish =>
    [challenge "V" transcript (.bit,1),
     ⟨"P",raw ++ [next],.none,fun _ xs => some xs.flatten,false⟩,
     finish [next,next+1] fun xs check =>
       match xs with
       | [[c],[a,b]] => b == c && check [[if swap then b else a]]
       | _ => false]

#guard
  [true,false].all fun a => [true,false].all fun b => [true,false].all fun swap =>
    (nested swap).toOption.any fun g =>
      let expected := #[some [a],some [a],some [true,a],some [b],some [a,b],some [!swap || a == b]]
      run g [[a],[b]] == some expected &&
        g.known "P" 1 == [0] && g.known "P" 4 == [0,1,2,3]

end Rounds.Examples
