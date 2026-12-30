module

public import security.Proofs.Causality
public import security.Proofs.Period
public import security.Proofs.Examples.Boolean
public import verity.protocols.Verity
public import verity.protocols.proof.SPOT
meta import security.Proofs.Causality
meta import security.Proofs.Period
meta import security.Proofs.Examples.Boolean
meta import verity.protocols.Verity
meta import verity.protocols.proof.SPOT

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false

set_option autoImplicit false
namespace Verity.Example.Programs
open Program Binary

private def constantBit (b : Bool) : Fin 1 → Initial × Bool := fun _ => (.constant,b)
private abbrev Requests : Rounds.Inputs := fun _ α => Option α
private def inputs (b : Bool) : Fin 3 → Initial × Bool :=
  fun i => (.privateInput,if i == 2 then b else i == 1)

private def experiment (b : Bool) (reply : Nat → Option Rounds.Message) :
    Properties.RunInputs Requests 3 :=
  ⟨{initial := inputs b}, fun _ => [], fun _ {_ _} request => request, reply⟩

-- The reference function always sends zero. The arbitrary program
-- can send its own input or echo a bit it has received.
private def guessing (visible coin : Bool) : Rounds.Protocol (Rounds.Local Requests) (Fin 0) Unit :=
  let finish : Rounds.Protocol (Rounds.Local Requests) (Fin 2) Unit := .step
    (.test "V" fun xs => xs[0]? == xs[1]?) #v[0,1] (.ret fun _ => 2)
  .step (.source "V" (some coin) (fun b => [b])) #v[] <|
    if visible then .step (.atParty "P" .none (fun _ _ => some [false])) #v[0] finish
    else .step (.atParty "P" .none (fun _ _ => some [false])) #v[] finish

private def guess : Program Op 3 := input .control (output 1 (output 1 (output 2 (output 0 done))))
private def receiveBit {n : Nat} (rest : Program Op (n+4)) : Program Op n :=
  input .routed (input .routed (input .routed (input .routed rest)))
private def echo : Program Op 3 :=
  input .control (receiveBit (output 1 (output 1 (output 6 (output 0 done)))))

private def inspect (g : Rounds.Protocol (Rounds.Local Requests) (Fin 0) Unit) (P : Program Op 3)
    (t : Properties.RunInputs Requests 3) :=
  let o := Properties.observe eval g "P" "V" P t
  (o.verdict,o.actual.map fun c => c.circuit.outputCount)

/-- The coin is always earlier in the schedule. Only a dependency makes
    it available. Accurate timing alone cannot exclude correlated setup. -/
theorem timing (b : Bool) :
    let t := experiment false (fun _ => some [b])
    inspect (guessing true b) echo t = (some true,some 4) ∧
    inspect (guessing false b) echo t = (some true,none) ∧
    inspect (guessing false b) guess (experiment b t.reply) = (some true,some 4) := by
  cases b <;> exact ⟨rfl,rfl,rfl⟩

#guard inspect (guessing false false) guess (experiment true (fun _ => some [true])) ==
  (some false,some 4)
#guard inspect (guessing false true) guess (experiment false (fun _ => some [true])) ==
  (some true,none)

-- Hold P and z fixed. Gate 6 is the delivered challenge, also used as
-- the data bit in the reply. Both challenge values use the same wiring.
#guard [false,true].all fun b => Id.run do
  let t := experiment false (fun _ => some [b])
  let some C := (Properties.observe eval (guessing true b) "P" "V" echo t).actual
    | return false
  let some g := Program.replySource C.circuit 0 (0 : Fin 1) | return false
  if hg : C.circuit.computed g = false then
    return g.val == 6 && C.input ⟨g,hg⟩ == b && C.trace eval g == b
  return false

-- A fixed external bit and an independent prover coin determine the guess.
-- Inserting a private attester action must not advance either party's tape.
private abbrev Draw : Rounds.Inputs := fun _ α => Bool → α

private def hiddenCoin (extra : Bool) : Rounds.Protocol (Rounds.Local Draw) (Fin 0) Unit :=
  let g : Rounds.Protocol (Rounds.Local Draw) (Fin 0) Unit :=
    .step (.source "V" (id : Bool → Bool) fun b => [b]) #v[] <|
    .step (.atParty "P" .none (fun _ _ => none)) #v[] <|
    .step (.test "V" fun xs => xs[0]? == xs[1]?) #v[0,1] (.ret fun _ => 2)
  if extra then (g.rewire (fun i => Fin.elim0 i)).comp (Rounds.Protocol.source "A" (id : Bool → Bool) fun b => [b]).withInput
  else g

private def maskedGuess : Program Op 3 :=
  input .control (input .external (input .randomness
    (.step (.gate .add) #v[4,5]
      (output 1 (output 1 (output 6 (output 0 done)))))))

private def guesses : Properties.Experiment Draw Op 3 where
  prover := [false,true].map fun b i => if i == 1 then [b] else []
  others := [false,true].map fun b i {_ _} request => some (request (i == 0 && b))
  nonempty := ⟨by simp,by simp⟩
  reply := fun _ z r i => some [xor ((z.external i).headD false) (r.1.val == 1)]

private def fixedInput (b : Bool) : Program.Input 3 :=
  { initial := inputs false, external := fun i => if i == 0 then [b] else [] }

theorem fixed_guess (extra b : Bool) :
    let results := guesses.runs.map fun r =>
      let t := guesses.inputs maskedGuess (fixedInput b) r
      Properties.observe eval (hiddenCoin extra) "P" "V" maskedGuess t
    results.length = 4 ∧ results.all (·.actual.isSome) = true ∧
      results.countP (·.verdict == some true) = 2 := by
  cases extra <;> cases b <;> exact ⟨rfl,rfl,rfl⟩

/-- Checking only successful replays would allow a table of aborts to
    conceal an accepting execution. Faithfulness rules out that table. -/
theorem aborts_cannot_replace_replies :
    let e : Properties.Experiment Draw Op 3 := {guesses with reply := fun _ _ _ _ => none}
    ¬ e.Faithful eval (hiddenCoin false) "P" "V" := by
  intro e faithful
  have eq := faithful maskedGuess (fixedInput false) (⟨0,by decide⟩,⟨0,by decide⟩)
    (fun _ => some [false]) (by decide +kernel)
  have : (none : Option Bool) = some true := congrArg Security.Outcome.verdict eq
  contradiction

-- Only a final verifier bit can certify a period.
#guard
  let verdict := fun q xs => Rounds.Protocol.source (I := Requests) q (some xs) id
  let t := experiment true (fun _ => some [true])
  (inspect (verdict "V" [true,true]) done t).1 == none &&
    (inspect (verdict "P" [true]) done t).1 == none &&
    (Properties.observe eval (verdict "V" [true]) "V" "V" done t).verdict == none

/-- One fixed input bit and one random bit precede the first reply. -/
theorem fresh (a b : Bool) :
    let g := guessing false (xor a b)
    let out := fun _ : Nat => some [xor a b]
    let P := maskedGuess
    let t := experiment false out
    let z : Program.Input 3 := { t.z with external := fun _ => [a] }
    inspect g P {t with z, coins := fun i => if i == 1 then [b] else []} = (some true,some 4) ∧
    inspect g P {t with z := {z with external := fun _ => [a,b]}} = (some true,none) := by
  cases a <;> cases b <;> exact ⟨rfl,rfl⟩

-- A skipped dependent round cannot reconsume an input. An independent
-- branch still runs. An empty reply has two bits, an abort has one.
#guard
  let g : Rounds.Protocol (Rounds.Local Requests) (Fin 0) Unit :=
    .step (.atParty "P" .none (fun _ _ => none)) #v[] <|
    .step (.atParty "P" .none (fun _ _ => none)) #v[0] <|
    .step (.test "V" fun _ => true) #v[] (.ret fun _ => 2)
  let stop : Program Op 3 := input .control (output 0 (input .control done))
  let empty : Program Op 3 := input .control (output 1 (output 0
    (input .control (input .routed (input .routed (output 0 done))))))
  inspect g stop (experiment false (fun _ => none)) == (some true,some 1) &&
    inspect g empty (experiment false (fun i => if i == 0 then some [] else none)) ==
      (some true,some 3) &&
    inspect g stop (experiment false (fun _ => some [])) == (some true,none)

/-- Exercise both SPOT challenges and an independent attester inside the
    actual period builder. The base check here only compares four bits. -/
private def combined (report : Option Bool) : Except String (Rounds.Protocol (Rounds.Local Requests) (Fin 0) Unit) :=
  let proof : Rounds.Protocol (Rounds.Local Requests) (Fin 1) Unit :=
    let stages := Rounds.spotStages (Op := Rounds.Local Requests)
      (.issue "V" (some [true],1)) (.read₂ "P" (some ()) fun _ _ xs => some xs)
      (.issue "V" (some [false],1))
    Verity.Dataflow.Program.comp (.letOp (.action (n := 4) (.test "V" fun xs => xs == [[true],[true],[true],[false]])) Sum.inr (.ret Sum.inr)) stages.withInput
  let memory : Rounds.Protocol (Rounds.Local Requests) (Fin 1) Unit :=
    .step (.atParty "A" (.ask report) (fun b _ => some [b])) #v[0] <|
    .step (.test "V" fun xs => xs == [[true]]) #v[1] (.ret fun _ => 2)
  (Rounds.period "V" (Rounds.Protocol.source "P" (some true) (fun b => [b]))
    (· == [true]) proof [memory])

-- The prover receives both the routed declaration and the fresh challenge.
private def two : Program Op 3 :=
  input .control (output 1 (output 1 (output 2 (output 0 <|
    input .control (receiveBit (receiveBit <|
      output 1 (output 1 (output 11 (output 0 <| input .control (output 0 (input .control done)))))))))))

#guard Id.run do
  let .ok a := combined (some true) | return false
  let .ok no := combined (some false) | return false
  let .ok absent := combined none | return false
  let both := (no.rewire fun i => Fin.elim0 i).comp a.withInput
  let t := experiment true (fun i => if i < 2 then some [true] else none)
  return inspect a two t == (some true,some 8) &&
    inspect no two t == (some false,some 8) &&
    inspect absent two t == (none,some 8) &&
    inspect both two t == (none,some 9) &&
    inspect both two {t with z := {initial := inputs false}} == (none,none)

/-- The two branches occupy different numbers of actual turns. Both can
    appear as checks in a period. No schedule is supplied by the caller. -/
private def branchCheck : Rounds.Protocol (Rounds.Local Requests) (Fin 1) Unit :=
  .cond (K := Fin 1) 0 (.ret id)
    (.step (.test "A" fun _ => true) #v[] (.ret fun _ => 1))
    (.letOp (.action (n := 1) (.test "V" fun xs => xs == [[true]])) Sum.inr (.ret Sum.inr))

#guard Id.run do
  let .ok g := Rounds.period "V" (.source "P" (some true) fun b => [b]) (fun _ => true)
    branchCheck [branchCheck] | return false
  let t := fun b => experiment b (fun _ => some [b])
  return inspect g guess (t true) == (some true,some 4) &&
    inspect g guess (t false) == (some true,some 4) &&
    ((t false).run "P" g).2.length == ((t true).run "P" g).2.length + 2

/-- One program, one constant operand used twice. The private selector
    chooses the operation. Neither instruction has the selector as a wire. -/
def chooseOp : Program Op 2 :=
  .branch 0 (.step (.gate .mul) #v[1,1] (output 2 done))
            (.step (.gate .add) #v[1,1] (output 2 done))

def given (b : Bool) : Fin 2 → Initial × Bool :=
  fun i => if i = 0 then (.privateInput,b) else (.constant,true)

def path (b : Bool) := start eval chooseOp (given b)
def result (b : Bool) :=
  (run (path b) [.transmit]).map (fun q => q.history.sent)

def operands (b : Bool) := ((unroll (path b)).circuit.sources ⟨2,by cases b <;> decide⟩).map (path b).history.value

theorem same_resources (b : Bool) :
    (path b).history.operations = 1 ∧ operands b = [true,true] ∧
    result b = some [b] := by
  cases b <;> exact ⟨rfl,rfl,rfl⟩

theorem control_matters : ¬ (operands ⟶[∞,0] result) := by
  intro fixed
  have impossible : some [false] = some [true] := fixed (u := false) (v := true) rfl
  contradiction

theorem charge_control : (fun b => (operands b,b)) ⟶[∞,0] result :=
  fun _ _ eq => congrArg result (Prod.mk.inj eq).2

/-- The selector can itself be a delivered bit. Here the circuit
    varies with the input stream. The stream then determines the reply
    even though the final arithmetic operands alone do not. -/
private def receiveOp : Program Op 1 :=
  input .external (.branch 1 (.step (.gate .mul) #v[0,0] (output 2 done))
                                 (.step (.gate .add) #v[0,0] (output 2 done)))

theorem received (b : Bool) :
    (run (start eval receiveOp (constantBit true)) [.deliver .external b,.transmit]).map
      (fun q => q.history.sent) = some [b] := by
  cases b <;> rfl

end Verity.Example.Programs
