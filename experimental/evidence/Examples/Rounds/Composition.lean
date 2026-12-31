module

public import verity.protocols.Verity
public import verity.protocols.proof.Recursion
public import verity.protocols.proof.SPOT
public import verity.protocols.accounting.compute.Ticket
public import evidence.Reference.Recursion
meta import verity.protocols.Verity
meta import verity.protocols.proof.Recursion
meta import verity.protocols.proof.SPOT
meta import verity.protocols.accounting.compute.Ticket
meta import evidence.Reference.Recursion

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false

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

private def run (g : RoundList Data) (bits : List Message) :=
  ((g.run nextBit).run bits).toOption.bind fun (h,rest) =>
    if rest.isEmpty then some h else none

private def results (g : RoundList Data) (bits : List Message) :=
  (run g bits).map fun h => g.outputs.map (fun i => h[i]?.join)

private def copy (p : Party) (i : Nat) : Round Data :=
  ⟨p,[i],.none,fun _ xs => xs.head?,true⟩

private def branch (p : Party) : Protocol (Local Data) (Fin 0) Unit :=
  .step (.source p .bit id) #v[] <|
  .step (.atParty "V" .none (fun _ xs => xs.head?)) #v[0] (.ret fun _ => 1)

-- The short child finishes first even when listed second.
#guard
  let other : Protocol (Local Data) (Fin 0) Unit :=
    .step (.source "B" .bit id) #v[] <|
    .step (.atParty "B" .none (fun _ xs => xs.head?)) #v[0] <|
    .step (.atParty "V" .none (fun _ xs => xs.head?)) #v[1] (.ret fun _ => 2)
  ((allChecks "V" [other,branch "A"]).bind lower).toOption.any fun g =>
    g.map (·.dependencies) == [[],[],[0],[1],[2],[3,4]] && g.outputs == [5] &&
    results g [[true],[false]] == some [some [false]]

-- The first child designates its first answer, then performs another
-- check. The earlier answer belongs to the child that finishes last.
#guard
  let early : Protocol (Local Data) (Fin 0) Unit :=
    .step (n := 0) (.test "V" fun _ => false) #v[] <|
    .step (n := 0) (.test "V" fun _ => true) #v[] (.ret fun _ => 0)
  let short : Protocol (Local Data) (Fin 0) Unit := .step (n := 0) (.test "V" fun _ => true) #v[] (.ret fun _ => 0)
  ((allChecks "V" [early,short]).bind lower).toOption.any fun g =>
    g.map (·.dependencies) == [[],[],[],[1,0]] && results g [] == some [some [false]]

-- A missing input aborts that branch only. Its descendants do not
-- consult the provider, and another party can finish.
private def available : Provider Data (Except String) :=
  fun {p _} request => match request with
    | .bit => pure (if p == "A" then none else some [true])

#guard
  ((allChecks "V" [branch "A",branch "B"]).bind lower).toOption.any fun g =>
    (g.run available).toOption == some #[none,some [true],none,some [true],none]

private def prior : RoundList Data :=
  [⟨"P",[],.ask .bit,fun x _ => some x,false⟩,challenge "V" [0] (.bit,1),copy "V" 1]
#guard (prior.project "V").map (fun (r,i) => (i,r.dependencies)) == [(1,[0]),(2,[1])]
#guard !(Protocol.ofRounds 0 [copy "P" 0]).toOption.isSome
#guard !RoundList.valid [copy "P" 1,challenge "V" [] (.bit,1)]
#guard !(Protocol.ofRounds 1 [copy "P" 0,copy "V" 1]).toOption.isSome
#guard !(allChecks "A" [branch "P"]).toOption.isSome
#guard !(Protocol.ofRounds (I := Data) 1 []).toOption.isSome
#guard !(Protocol.ofRounds 1 [copy "V" 1]).toOption.isSome
#guard !(period "V" (Protocol.source (I := Data) "P" .bit id) (fun _ => true)
  (.step (.test "V" fun _ => true) #v[0] (.ret fun _ => 1))
  [.step (.test "A" fun _ => true) #v[0] (.ret fun _ => 1)]).toOption.isSome
#guard !(run prior []).isSome
#guard !(run prior [[],[],[]]).isSome

-- The same code accepts distinct inputs or a repeated value.
#guard
  ((allChecks "V" [branch "P",branch "P"]).bind lower).toOption.any fun g =>
    [false,true].all fun a => [false,true].all fun b =>
      run g [[a],[b]] == some #[some [a],some [b],some [a],some [b],some [a && b]]

-- Supply the same private bit again for opening. An inconsistent opening
-- changes the verdict even though both rounds ran normally.
private def work : Protocol (Local Data) (Fin 1) Unit :=
  liveTicketAndOpening "P" "V" .bit (.bit,1) (.bit,1) (fun x _ => some x) (fun x _ _ => some x)
    (fun xs => xs[2]? == xs[4]?)

#guard
  (lower ((work.rewire fun _ => .inr ()).comp (Protocol.source "P" .bit id).withInput)).toOption.any fun g =>
    [false,true].all fun c => [false,true].all fun d =>
      run g [[],[true],[c],[false],[d]] == some #[some [],some [true],some [c],some [false],some [d],some [c == d]]

-- An abort blocks descendants. The same party's next independent round
-- still gets its own input.
#guard
  let g : RoundList Data := [⟨"P",[],.none,fun _ _ => none,false⟩,challenge "V" [0] (.bit,1),
    challenge "V" [] (.bit,1),copy "V" 1,copy "V" 2]
  results g [[true]] == some [none,some [true]]

#guard
  (prior.followedBy prior).toOption.any fun g =>
    g.outputs == [2,5] && results g [[],[false],[],[true]] == some [some [false],some [true]]

private def predict : RoundList Data :=
  [⟨"P",[],.ask .bit,fun x _ => some x,false⟩,verdict "V" [0,1] fun xs => xs[0]? == xs[1]?]
private def guess : RoundList Data := challenge "V" [] (.bit,1) :: predict

-- A second child can give P the answer before its guess.
#guard
  let compare := fun (early : Bool) =>
    let reveal : Protocol (Local Data) (Fin 1) Unit :=
      .step (.atParty "P" .none (fun _ xs => xs.head?)) #v[0] <|
      .step (.test "V" fun _ => true) #v[1] (.ret fun _ => 2)
    let test := (Protocol.ofRounds 1 predict).toOption.get (by rfl)
    let children := if early then [reveal,test] else [test,reveal]
    (allChecks "V" children).toOption.any fun g =>
      (lower ((g.rewire fun _ => .inr ()).comp (Protocol.source "V" .bit id).withInput)).toOption.any fun q =>
        let i := if early then 2 else 1
        q[i]?.any (fun r => r.dependencies.isEmpty) && (q.known "P" i).contains 0 == early
  compare true && compare false

#guard
  let later : RoundList Data := guess ++ [copy "P" 0]
  !(later.known "P" 2).contains 0 && (later.known "V" 2).contains 1 &&
    (later.known "P" 3).contains 0

/-- Test argument only. Explicitly disclose every opening. -/
def disclose {I : Inputs} (p v : Party) (next : Nat) (statement raw : List Nat)
    (check : List Message → List Message → Bool) : RoundList I :=
  let reveal := fun i => (⟨p,statement ++ [i],.none,fun _ xs => xs.getLast?,false⟩ : Round I)
  raw.map reveal ++ [verdict v (statement ++ List.range' next raw.length) fun xs =>
    check (xs.take statement.length) (xs.drop statement.length)]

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

private def commit (i : Nat) (m coins : Message) := (i == 0) :: (coins ++ m)

private def prepare (g : RoundList Data) {s} (h : VerifierRounds g "V" s) :=
  conceal "P" "V" g h (fun _ => .bit) commit

private def reveal (g : RoundList Data) {s} (h : VerifierRounds g "V" s) :=
  (prepare g h).bind fun a => recurseList a (disclose "P" "V")

#guard
  (reveal guess issued).toOption.any fun g =>
    (g.project "V").map (fun (r,_) => r.dependencies) == [[],[0,3,4,5]] &&
    [true,false].all fun a => [true,false].all fun b =>
      results g [[a],[b],[]] == some [some [a == b]] &&
        results guess [[a],[b]] == results g [[a],[b],[]]

-- The verifier can neither read the raw openings directly nor drop the statement.
#guard (prepare guess issued).toOption.any fun a =>
  !(recurseList a (fun _ s raw _ => [verdict "V" (s ++ raw) fun _ => true])).toOption.isSome &&
  !(recurseList a (fun _ _ _ _ => [verdict "V" [] fun _ => true])).toOption.isSome

-- The verdict is the first reader of both replies. Recursion must
-- nevertheless receive both commitments before issuing the first bit.
private def twoReplies : RoundList Data :=
  [⟨"P",[],.ask .bit,fun x _ => some x,false⟩,
   ⟨"P",[],.ask .bit,fun x _ => some x,false⟩,
   challenge "V" [] (.bit,1), challenge "V" [] (.bit,1),
   verdict "V" [0,1,2,3] fun xs => xs.take 2 == xs.drop 2]

private theorem ordered : VerifierRounds twoReplies "V" [(.bit,1),(.bit,1)] :=
  ⟨rfl,rfl,_,_,rfl⟩

#guard (reveal twoReplies ordered).toOption.any fun g =>
  ((g.project "V").take 2).map (fun (r,_) => r.dependencies) == [[2,5],[6]]

-- Packing two guesses changes the number of commitments visible before
-- the first challenge, even though both challenge schedules are identical.
private def packedReply : RoundList Data :=
  [⟨"P",[],.ask .bit,fun x _ => some x,false⟩,
   challenge "V" [] (.bit,1), challenge "V" [] (.bit,1),
   verdict "V" [0,1,2] fun xs => xs.head? == some xs.tail.flatten]

private theorem packedIssued : VerifierRounds packedReply "V" [(.bit,1),(.bit,1)] :=
  ⟨rfl,rfl,_,_,rfl⟩

#guard
  let firstReads := fun (g : RoundList Data) => (g.project "V").head?.map fun (r,_) => r.dependencies.length
  (reveal packedReply packedIssued).toOption.map firstReads == some (some 1) &&
  (reveal twoReplies ordered).toOption.map firstReads == some (some 2)

-- Abort at the second commitment. Neither challenge consumes a bit.
#guard (reveal twoReplies ordered).toOption.any fun g =>
  let broken := g.modify 5 (fun r => {r with function := fun _ _ => none})
  (run broken [[true],[],[false],[]]).any fun h => h[6]? == some none && h[7]? == some none

-- The inner proof uses the issued bit. A second challenge arrives later.
private def inner : RoundList Data :=
  [challenge "V" [] (.bit,1), ⟨"P",[0],.none,fun _ xs => xs.head?,false⟩,
    verdict "V" [0,1] fun xs => xs[0]? == xs[1]?]

private theorem innerIssued : VerifierRounds inner "V" [(.bit,1)] :=
  ⟨rfl,rfl,_,_,rfl⟩

private def nested (swap : Bool) : Except String (RoundList Data) := do
  let a ← prepare inner innerIssued
  recurseList a fun next statement raw check =>
    [challenge "V" statement (.bit,1),
     ⟨"P",raw ++ [next],.none,fun _ xs => some xs.flatten,false⟩,
     verdict "V" (statement ++ [next,next+1]) fun xs =>
       match xs.drop statement.length with
       | [[c],[a,b]] => b == c && check (xs.take statement.length) [[if swap then b else a],[]]
       | _ => false]

#guard
  [true,false].all fun a => [true,false].all fun b => [true,false].all fun swap =>
    (nested swap).toOption.any fun g =>
      let expected := #[some [a],some [a],some [],some [true,a],some [b],some [a,b],some [!swap || a == b]]
      run g [[a],[],[b]] == some expected &&
        g.known "P" 1 == [0] && g.known "P" 5 == [0,1,2,3,4]

end Rounds.Examples
