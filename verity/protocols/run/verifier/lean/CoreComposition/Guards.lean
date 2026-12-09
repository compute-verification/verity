module

public import CoreComposition.Cases
public import CoreComposition.List
public import CoreComposition.Same
public import CoreComposition.Stubs
public import CoreComposition.Tie
meta import CoreComposition.Cases
meta import CoreComposition.List
meta import CoreComposition.Same
meta import CoreComposition.Stubs
meta import CoreComposition.Tie

/-!
The `#guard`s that pin the composition's verdict rule on a product of two stubs, `a` and `b` (`Core.Example.protocol`,
k = 2): every pair of the subprotocols' verdicts, any rejection rejecting the whole; a commitment that doesn't bind their digests; and
every way the cases can fail to fit the composition. Then three stubs `a`, `b` and `c` of which `a` and `c` must commit
to one record (`same`): a pair that didn't refused whatever the subprotocols answer. Then the same three with `a` and `b`
also on one store (`tiedSame`): two stores refused unless `same` rejects already. Then the same three as a spec
(`list`), whose statement states the record and the store once: the honest run on the same cases, and each
subprotocol's refusal of a case that names another value.
-/

@[expose] public section

namespace Core.Composition.Guards

open Cases

private def toy : Protocol := product "verity/toy/v0" [Stub.stub "a", Stub.stub "b"]

private def answer (xs : List Stubbed) (ps : List Stubbed := xs) (c : ByteArray := commitmentOf toy xs) : Answer :=
  Cases.answer toy xs ps c

private def verdict (xs : List Stubbed) (ps : List Stubbed := xs) (c : ByteArray := commitmentOf toy xs) : Verdict :=
  (answer xs ps c).verdict

#guard ordered [Stub.stub "a", Stub.stub "b"]
#guard !ordered [Stub.stub "b", Stub.stub "a"] && !ordered [Stub.stub "a", Stub.stub "a"]

-- every pair of verdicts: accept only when both accept, and a rejection rejects the whole beside an undecided subprotocol
#guard verdict [accepts "a", accepts "b"] == .accept
#guard verdict [accepts "a", rejects "b"] == .reject
#guard verdict [rejects "a", accepts "b"] == .reject
#guard verdict [accepts "a", undecided "b"] == .undecided
#guard verdict [undecided "a", accepts "b"] == .undecided
#guard verdict [undecided "a", undecided "b"] == .undecided
#guard verdict [rejects "a", rejects "b"] == .reject
#guard verdict [rejects "a", undecided "b"] == .reject
#guard verdict [undecided "a", rejects "b"] == .reject
#guard (answer [undecided "a", rejects "b"]).reason == some "b reject: 1 of 2 sampled proof blocks failed"
#guard (answer [undecided "a", undecided "b"]).reason ==
  some "a undecided: 1 of the 2 proof blocks sampled; b undecided: 1 of the 2 proof blocks sampled"

-- a subprotocol whose own commitment doesn't decode rejects, and so the whole, beside an undecided one
#guard verdict [undecided "a", { accepts "b" with root := ByteArray.empty }] == .reject
#guard (answer [undecided "a", { accepts "b" with root := ByteArray.empty }]).reason ==
  some "b reject: commitment: a root is 32 bytes, not 0"

-- the commitment must bind the subprotocols' digests: a wrong one rejects, beside an undecided subprotocol too
#guard verdict [accepts "a", accepts "b"] (c := commitmentOf toy [accepts "a", { accepts "b" with root := ⟨#[1]⟩ }])
  == .reject
#guard verdict [accepts "a", undecided "b"] (c := bind "verity/other/v0" [("a", (accepts "a").root), ("b", (accepts "b").root)])
  == .reject
#guard (answer [accepts "a", undecided "b"] (c := ⟨(List.replicate 64 0).toArray⟩)).reason ==
  some "the commitment does not bind the components' digests"
#guard (answer [accepts "a", accepts "b"] (c := ByteArray.empty)).reason ==
  some "commitment: the binding of the components' digests is 64 bytes, not 0"

-- on acceptance the subprotocols' public outputs and profiles, keyed by id; otherwise nothing
#guard (answer [accepts "a", accepts "b"]).published.map (·.compress) == some "{\"a\":{\"passed\":2},\"b\":{\"passed\":2}}"
#guard (answer [accepts "a", accepts "b"]).profile.map (fun j => (j.getObjValD "a" == j.getObjValD "b", j.getObjValD "c"))
  == some (true, .null)
#guard (answer [accepts "a", undecided "b"]).published.isNone && (answer [accepts "a", undecided "b"]).profile.isNone
#guard (answer [accepts "a", rejects "b"]).published.isNone && (answer [accepts "a", rejects "b"]).profile.isNone

private def readsBack (a : Answer) : Bool :=
  match Answer.ofJson a.toJson, a.canonical with
  | .ok b, .ok s => b.canonical.toOption == some s
  | _, _ => false

-- every verdict's answer reads back through `Answer.ofJson`, which a protocol consuming the composition's answer reads
#guard [answer [accepts "a", accepts "b"], answer [accepts "a", undecided "b"], answer [undecided "a", rejects "b"],
  answer [accepts "a"] [accepts "a"], answer [accepts "a", accepts "b"] (c := ByteArray.empty)].all readsBack

-- the cases must fit the composition: each subprotocol named once, in order, under the composition's params
#guard (answer [accepts "a"] [accepts "a"]).reason == some "params: b is missing"
#guard (answer [accepts "a"] [accepts "a", accepts "b"]).reason == some "evidence: b is missing"
#guard (answer [accepts "a", accepts "b", accepts "c"] [accepts "a", accepts "b"]).reason ==
  some "evidence: c is not a component of this composition"
#guard (answer [accepts "a", accepts "b"] [accepts "b", accepts "a"]).reason ==
  some "params: name each component once, in the order of their ids (a, b)"
#guard (answer [accepts "a", accepts "b"] [accepts "a", accepts "a", accepts "b"]).reason ==
  some "params: name each component once, in the order of their ids (a, b)"
#guard (answer [accepts "a", accepts "b"] [accepts "a", { accepts "b" with k := 1 }]).reason ==
  some "evidence: b's case carries params other than the composition's"
#guard (toy.answer "{\"components\":[]}".toUTF8 (commitmentOf toy []) "{\"components\":[]}".toUTF8).reason ==
  some "params: a is missing"
#guard (toy.answer (paramsOf [accepts "a", accepts "b"]).toUTF8 (commitmentOf toy [accepts "a", accepts "b"])
  "{\"components\": []}".toUTF8).reason == some "evidence: not canonical JSON (compact, keys sorted, integers only)"
#guard (toy.answer "{\"components\":[],\"x\":1}".toUTF8 (commitmentOf toy []) "{\"components\":[]}".toUTF8).reason ==
  some "params: the composition's params: the keys must be [components], not [components, x]"
#guard (toy.answer (paramsOf [accepts "a", accepts "b"]).toUTF8 (commitmentOf toy [accepts "a", accepts "b"])
  "{\"components\":[{\"id\":\"a\"}]}".toUTF8).reason ==
  some "evidence: a component's case: the keys must be [commitment, evidence, id, params], not [id]"

private def sameToy : Protocol := same "verity/toy/v2" ["a", "c"] [Stub.stub "a", Stub.stub "b", Stub.stub "c"]

private def answerS (xs : List Stubbed) (c : ByteArray := commitmentOf sameToy xs) : Answer :=
  Cases.answer sameToy xs (c := c)

private def hex (b : Nat) : String := String.join (List.replicate 32 s!"0{b}")

private def stray (x : Stubbed) : Stubbed := { x with root := ⟨(List.replicate 32 9).toArray⟩ }

-- `a` and `c` committed to one record: the verdict is `product`'s, whatever `b` committed to
#guard (answerS [accepts "a", accepts "b", accepts "c"]).verdict == .accept
#guard (answerS [accepts "a", stray (accepts "b"), accepts "c"]).verdict == .accept
#guard (answerS [accepts "a", undecided "b", accepts "c"]).verdict == .undecided
#guard (answerS [rejects "a", accepts "b", accepts "c"]).reason == some "a reject: 1 of 2 sampled proof blocks failed"
-- `a` and `c` committed to two: refused once the cases fit, whatever the subprotocols answer
#guard (answerS [accepts "a", accepts "b", stray (accepts "c")]).reason ==
  some s!"record: a committed {hex 7}, c committed {hex 9}"
#guard (answerS [accepts "a", undecided "b", stray (undecided "c")]).verdict == .reject
#guard (answerS [rejects "a", accepts "b", stray (accepts "c")]).reason ==
  some s!"record: a committed {hex 7}, c committed {hex 9}"
#guard (answerS [accepts "a", accepts "b", stray (accepts "c")]).published.isNone
#guard (answerS [accepts "a", stray (accepts "c")]).reason == some "params: b is missing"
-- a commitment that doesn't decode rejects as its subprotocol
#guard (answerS [accepts "a", accepts "b", { accepts "c" with root := ByteArray.empty }]).reason ==
  some "c reject: commitment: a root is 32 bytes, not 0"

private def reads (s : String) : String × (Case → Option (List ByteArray)) :=
  (s, fun k => ((Stub.stub s).commitment k.commitment).toOption.map fun c => [(Stub.stub s).digest c])

private def tiedToy : Protocol :=
  tiedSame "verity/toy/v3" ["a", "c"] [⟨"store", [reads "a", reads "b"]⟩] [Stub.stub "a", Stub.stub "b", Stub.stub "c"]

private def answerT (xs : List Stubbed) (c : ByteArray := commitmentOf tiedToy xs) : Answer :=
  Cases.answer tiedToy xs (c := c)

-- `a` and `b` on one store and `a` and `c` on one record: the verdict is `product`'s
#guard (answerT [accepts "a", accepts "b", accepts "c"]).verdict == .accept
#guard (answerT [accepts "a", undecided "b", accepts "c"]).verdict == .undecided
-- `a` and `b` on two stores: refused once the cases fit, unless `same` rejects already, and nothing is published
#guard (answerT [accepts "a", stray (accepts "b"), accepts "c"]).reason == some "store: a and b named different values"
#guard (answerT [undecided "a", stray (undecided "b"), accepts "c"]).verdict == .reject
#guard (answerT [accepts "a", stray (accepts "b"), accepts "c"]).published.isNone
#guard (answerT [accepts "a", stray (accepts "b"), rejects "c"]).reason == some "c reject: 1 of 2 sampled proof blocks failed"
#guard (answerT [accepts "a", stray (accepts "b"), stray (accepts "c")]).reason ==
  some s!"record: a committed {hex 7}, c committed {hex 9}"
#guard (answerT [accepts "a", stray (accepts "b")]).reason == some "params: c is missing"
-- a commitment that doesn't decode rejects as its subprotocol
#guard (answerT [accepts "a", { accepts "b" with root := ByteArray.empty }, accepts "c"]).reason ==
  some "b reject: commitment: a root is 32 bytes, not 0"

open Lean (Json)
open Flock (V)

private def listToy : Hosted :=
  list "verity/toy/v3" ["a", "c"] [⟨"store", [reads "a", reads "b"]⟩] [Stub.stub "a", Stub.stub "b", Stub.stub "c"]

private def root (b : Nat) : ByteArray := ⟨(List.replicate 32 b.toUInt8).toArray⟩

private def published (x : Stubbed) : Json :=
  Protocol.outputs ((Stub.stub x.id).answer (stubParams x).toUTF8 x.root (stubEvidence x).toUTF8)

private def given (x : Stubbed) : ByteArray := Protocol.frame #[x.root, (stubEvidence x).toUTF8]

/-- The refusals of `h`'s honest run, each with its run, where the prover says the statement that states `values` and
`outputs` and the entries' provers are given `inputs`; none where the verifier accepts. -/
private def refusalsOf (h : Hosted) (params : V (List Json)) (outputs : List (String × Json))
    (values : List (String × ByteArray)) (inputs : List ByteArray) : List (List Nat × String) :=
  let statement := Json.mkObj [("outputs", Json.mkObj outputs),
    ("values", Json.mkObj (values.map fun (what, value) => (what, Flock.hexOf value)))]
  let run : V Json := do
    h.honest <| Json.mkObj [("params", .arr (← params).toArray), ("statement", Json.null),
      ("given", Flock.hexOf (Protocol.frame #[statement.compress.toUTF8, Protocol.frame inputs.toArray])),
      ("coins", (0 : Nat)), ("fuel", (64 : Nat))]
  match run with
  | .error why => [([], why)]
  | .ok answer =>
    let listed := ((answer.getObjVal? "refusals").toOption.bind fun r => (r.getArr?).toOption).getD #[]
    let all := listed.toList.map fun r =>
      (((r.getObjValAs? (List Nat) "run").toOption).getD [], ((r.getObjValAs? String "reason").toOption).getD "")
    if (answer.getObjValAs? Bool "bit").toOption == some true then all else if all.isEmpty then [([], "no bit")] else all

/-- `listToy`'s refusals on the cases `xs`, where each stub's stated outputs are what `outputs` gives of it. -/
private def refusals (xs : List Stubbed) (values : List (String × ByteArray) := [("record", root 7), ("store", root 7)])
    (outputs : Stubbed → Json := published) : List (List Nat × String) :=
  refusalsOf listToy (xs.mapM fun x => Flock.JsonParse.parse (stubParams x)) (xs.map fun x => (x.id, outputs x)) values
    (xs.map given)

#guard listToy.spec.id == "verity/toy/v3" && listToy.spec.parties == [.verifier, .prover]
-- the three on one record and one store, each publishing what the statement states: accepted
#guard refusals [accepts "a", accepts "b", accepts "c"] == []
-- `b` on another store, `c` on another record: its own last round refuses, and so the list's
#guard refusals [accepts "a", stray (accepts "b"), accepts "c"]
  == [([1, 1], STRAY "store" "b"), ([1], LIST), ([], STATED)]
#guard refusals [accepts "a", accepts "b", stray (accepts "c")]
  == [([1, 2], STRAY "record" "c"), ([1], LIST), ([], STATED)]
-- a prover that says another store: both that name the store refuse
#guard refusals [accepts "a", accepts "b", accepts "c"] [("record", root 7), ("store", root 9)]
  == [([1, 0], STRAY "store" "a"), ([1, 1], STRAY "store" "b"), ([1], LIST), ([], STATED)]
#guard refusals [accepts "a", accepts "b", accepts "c"] [("record", root 7)]
  == [([1, 0], UNSTATED "store"), ([1, 1], UNSTATED "store"), ([1], LIST), ([], STATED)]
-- an undecided subprotocol is no accept, and one that publishes another thing than the statement's is refused
#guard match refusals [accepts "a", undecided "b", accepts "c"] with
  | [([1, 1], why), ([1], list), ([], last)] => why.startsWith "b: undecided: " && list == LIST && last == STATED
  | _ => false
#guard refusals [accepts "a", accepts "b", accepts "c"] (outputs := fun _ => .null)
  == [([1, 0], s!"a: {Protocol.OUTPUTS}"), ([1, 1], s!"b: {Protocol.OUTPUTS}"), ([1, 2], s!"c: {Protocol.OUTPUTS}"),
      ([1], LIST), ([], STATED)]

def RETURNED : String := "d: the coin did not come back"

/-- A spec with rounds of its own: the prover names a store, the verifier flips a coin, and the prover returns it. -/
def returning : Spec where
  id := "d"
  Params := Unit
  Statement := Json
  Input := ByteArray
  parties := [.prover, .verifier]
  order _ _ :=
    .round (Protocol.sent fun store => pure store) fun _ =>
    .round (.random .verifier [.prover] 1) fun coin =>
    .round { sender := .prover, receivers := [.verifier], size := 1,
             compute := fun view => pure (view.held.bytes 1) } fun back =>
    .last fun _ => if back == coin then pure () else throw RETURNED

/-- `returning` as an entry (`Entry.ofRun`): its case's commitment is the store its prover named. -/
def rounds : Entry :=
  .ofRun [] [⟨"store", [("d", fun k => some [k.commitment])]⟩] (Stub.stub "d")
    { spec := returning, params := fun _ => pure (), statement := fun j => pure j, input := fun store => pure store }
    id fun _ held => pure (.empty, held.bytes 0, .empty)

private def listRounds : Hosted :=
  listOf "verity/toy/v4" [rounds, Entry.ofCheck [] [⟨"store", [reads "b"]⟩] (Stub.stub "b")]

private def roundsRefusals (store : ByteArray) (x : Stubbed) : List (List Nat × String) :=
  refusalsOf listRounds (do pure [Json.null, ← Flock.JsonParse.parse (stubParams x)]) [(x.id, published x)]
    [("store", root 7)] [store, given x]

-- an entry may be a spec with rounds of its own: its run is accepted where what its verifier holds names the
-- statement's store, and refused where it names another
#guard listRounds.spec.parties == [.verifier, .prover]
#guard roundsRefusals (root 7) (accepts "b") == []
#guard roundsRefusals (root 9) (accepts "b") == [([1, 0], STRAY "store" "d"), ([1], LIST), ([], STATED)]
#guard roundsRefusals (root 7) (stray (accepts "b")) == [([1, 1], STRAY "store" "b"), ([1], LIST), ([], STATED)]

end Core.Composition.Guards
