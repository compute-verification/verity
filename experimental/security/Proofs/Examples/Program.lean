import security.Proofs.Causality
import security.Proofs.Period
import security.Proofs.Examples.Boolean
import verity.protocols.Verity
import verity.protocols.proof.SPOT

set_option autoImplicit false
namespace Verity.Example.Programs
open Program Binary

private def publicBit (b : Bool) : Fin 1 → Initial × Bool := fun _ => (.publicInput,b)
private abbrev Requests : Rounds.Inputs := fun _ α => Option α
private def inputs (b : Bool) : Fin 3 → Initial × Bool :=
  fun i => (.privateInput,if i == 2 then b else i == 1)

private def experiment (b : Bool) (reply : Nat → Option Rounds.Message) :
    Properties.RunInputs Requests 3 :=
  ⟨inputs b, fun _ => [], fun _ {_ _} request => request, reply⟩

-- The reference function always sends zero. The arbitrary program
-- can send its own input or echo a bit it has received.
private def guessing (visible coin : Bool) : Rounds.Protocol Requests :=
  [Rounds.challenge "V" [] (some [coin],1),
   ⟨"P", if visible then [0] else [], .none, fun _ _ => some [false], false⟩,
   Rounds.verdict "V" [0,1] fun xs => xs[0]? == xs[1]?]

private def guess : Program Op 3 := .send 1 (.send 1 (.send 2 (.send 0 .halt)))
private def echo : Program Op 3 :=
  .receive (.message "V") (.receive (.message "V") (.receive (.message "V")
    (.receive (.message "V") (.send 1 (.send 1 (.send 5 (.send 0 .halt)))))))

private def inspect (g : Rounds.Protocol Requests) (i : Nat) (P : Program Op 3)
    (t : Properties.RunInputs Requests 3) :=
  let o := Properties.observe eval g "P" "V" i P t
  (o.verdict,o.actual.map fun c => c.1.outputCount)

/-- The coin is always earlier in the schedule. Only a dependency makes
    it available. Accurate timing alone cannot exclude correlated setup. -/
theorem timing (b : Bool) :
    let t := experiment false (fun _ => some [b])
    inspect (guessing true b) 0 echo t = (some true,some 4) ∧
    inspect (guessing false b) 0 echo t = (some true,none) ∧
    inspect (guessing false b) 0 guess (experiment b t.reply) = (some true,some 4) := by
  cases b <;> exact ⟨rfl,rfl,rfl⟩

#guard inspect (guessing false false) 0 guess (experiment true (fun _ => some [true])) ==
  (some false,some 4)
#guard inspect (guessing false true) 0 guess (experiment false (fun _ => some [true])) ==
  (some true,none)

-- A malformed decision, a private output, or an absent period cannot
-- become a positive verdict. Coinciding parties cannot replace V.
#guard
  let verdict : Rounds.Protocol Requests := [⟨"V",[],.none,fun _ _ => some [true,true],true⟩]
  let t := experiment true (fun _ => some [true])
  (inspect verdict 0 .halt t).1 == none &&
    (inspect verdict 1 .halt t).1 == none &&
    Properties.decision verdict "V" "V" 0 == none &&
    Properties.decision verdict "P" "B" 0 == none

/-- The two environment bits precede the first attempted reply. -/
theorem fresh (a b : Bool) :
    let g := guessing false (xor a b)
    let out := fun _ : Nat => some [xor a b]
    let P : Program Op 3 := .receive .external (.receive .randomness
      (.compute .add (fun i => if i == 0 then 3 else 4)
        (.send 1 (.send 1 (.send 5 (.send 0 .halt))))))
    let t := experiment false out
    inspect g 0 P {t with fresh := fun _ => [.external a,.coin b]} = (some true,some 4) ∧
    inspect g 0 P {t with fresh := fun _ => [.external a,.external b]} = (some true,none) := by
  cases a <;> cases b <;> exact ⟨rfl,rfl⟩

-- A skipped dependent round cannot reconsume an input. An independent
-- branch still runs. An empty reply has two bits, an abort has one.
#guard
  let g : Rounds.Protocol Requests :=
    [⟨"P",[],.none,fun _ _ => none,false⟩,
     ⟨"P",[0],.none,fun _ _ => none,false⟩, Rounds.verdict "V" [] (fun _ => true)]
  let stop : Program Op 3 := .send 0 .halt
  let empty : Program Op 3 := .send 1 (.send 0 stop)
  inspect g 0 stop (experiment false (fun _ => none)) == (some true,some 1) &&
    inspect g 0 empty (experiment false (fun i => if i == 0 then some [] else none)) ==
      (some true,some 3) &&
    inspect g 0 stop (experiment false (fun _ => some [])) == (some true,none)

/-- Exercise both SPOT challenges and an independent attester inside the
    actual period builder. The base check here only compares four bits. -/
private def combined (report : Option Bool) : Except String (Rounds.Protocol Requests) :=
  let proof : Rounds.Graph Requests 1 :=
    let stages := Rounds.spotStages (Op := Rounds.Action Requests)
      (.challenge "V" (some [true],1)) (.reply₂ "P" (some ()) fun _ _ xs => some xs)
      (.challenge "V" (some [false],1))
    stages.plug (.apply (n := 4)
      (.test "V" fun xs => xs == [[true],[true],[true],[false]]) Sum.inr (.ret Sum.inr))
  let memory : Rounds.Graph Requests 1 :=
    .step ⟨"A",.ask report,fun b _ => some [b]⟩ #v[0] <|
    .step (.test "V" fun xs => xs == [[true]]) #v[1] (.ret fun _ => 2)
  (Rounds.period "V" (Rounds.Graph.source "P" (some true) (fun b => [b]))
    (· == [true]) proof [memory]).bind Rounds.lower

-- Send the declaration, echo the first challenge, abort the next declaration.
private def two : Program Op 3 :=
  .send 1 (.send 1 (.send 2 (.send 0 (.receive (.message "V")
    (.receive (.message "V") (.receive (.message "V") (.receive (.message "V")
      (.send 1 (.send 1 (.send 5 (.send 0 (.send 0 .halt))))))))))))

#guard Id.run do
  let .ok a := combined (some true) | return false
  let .ok no := combined (some false) | return false
  let .ok absent := combined none | return false
  let .ok both := a.followedBy a | return false
  let t := experiment true (fun i => if i < a.length then some [true] else none)
  return inspect a 0 two t == (some true,some 8) &&
    inspect no 0 two t == (some false,some 8) &&
    inspect absent 0 two t == (none,some 8) &&
    inspect both 0 two t == (some true,some 8) &&
    inspect both 1 two t == (none,some 9) &&
    inspect both 0 two {t with initial := inputs false} == (some true,none)

/-- One program, one constant operand used twice. The private selector
    chooses the operation. Neither instruction has the selector as a wire. -/
def chooseOp : Program Op 2 :=
  .branch 0 (.compute .mul (fun _ => 1) (.send 2 .halt))
            (.compute .add (fun _ => 1) (.send 2 .halt))

def given (b : Bool) : Fin 2 → Initial × Bool :=
  fun i => if i = 0 then (.privateInput,b) else (.publicInput,true)

def path (b : Bool) := start eval chooseOp (given b)
def result (b : Bool) :=
  (run (path b) [.transmit]).map (fun q => q.history.sent)

def operands (b : Bool) := ((unroll (path b)).sources ⟨2,by cases b <;> decide⟩).map (path b).history.value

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
  .receive .external (.branch 1 (.compute .mul (fun _ => 0) (.send 2 .halt))
                                 (.compute .add (fun _ => 0) (.send 2 .halt)))

theorem received (b : Bool) :
    (run (start eval receiveOp (publicBit true)) [.deliver .external b,.transmit]).map
      (fun q => q.history.sent) = some [b] := by
  cases b <;> rfl

end Verity.Example.Programs
