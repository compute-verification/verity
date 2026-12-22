import evidence.Constructions.Recursion
import verity.protocols.proof.SPOT
import verity.protocols.Verity
import verity.protocols.Sharing
import security.Proofs.Causality
import security.Proofs.Period
import security.Proofs.Examples.Boolean

set_option autoImplicit false
namespace Verity.Example.Programs
open Program Binary
open Exchange (prover verifier)

private def publicBit (b : Bool) : Fin 1 → Initial × Bool := fun _ => (.publicInput,b)
private def localBits (_ : Nat) : List Fresh := []
private abbrev Script := Exchange.Script (fun _ => Unit) Unit
private def put : Script := do
  let _ ← Exchange.publish (pure fun _ => .pure fun _ : Fin 1 => false)
private def coin : Script := do
  let _ ← Exchange.random 1
private def together := Exchange.build (Exchange.parallel coin put)
private def later := Exchange.build (coin *> put)
private def echo : Program Op 1 := .receive .challenge (.send 1 .halt)
private def guess : Program Op 1 := .send 0 (.receive .challenge .halt)
private def bit (b : Bool) : Exchange.Fresh := fun _ => some fun _ => b

/-- Test an arbitrary prover on the actual party loop. The reference
    sends zero. The candidate can send either bit. -/
private def checkReply (P : Program Op 1) (a : Exchange.Protocol (fun _ => Unit) verifier)
    (input challenge answer : Bool) : Bool :=
  let out := (withReplies a (bit answer)).simulate [prover,verifier]
    (fun _ _ => ()) (fun _ => bit challenge)
  out.toOption.any fun r =>
    r.verdict == some true && (replay eval P (publicBit input) localBits a r.sent).isSome

/-- Exercise a shared declaration, two challenges, work and two
    independent reports. A second period asks for one more message. -/
private def composed : Exchange.Script (fun _ => Bool) Unit := do
  let yes : Message 1 := Thunk.pure (fun _ => true)
  Exchange.period Exchange.prover (fun _ => yes) (fun d _ => d 0)
    (fun d => do
      let request ← Exchange.spot Exchange.prover 1 1 (pure fun _ _ => yes)
        ((fun x _ root _ => if x 0 == root 0 then some (x 0) else none) <$> d)
      let answer ← Exchange.publish (pure fun _ => yes)
      Exchange.check ((fun q b _ => q == some (b 0)) <$> request <*> answer))
    [fun d => discard <| Exchange.checkedMessage Exchange.prover (pure fun _ => yes) ((fun x b _ => x 0 == b 0) <$> d),
     fun d => discard <| Exchange.checkedMessage Exchange.networkAttester (pure fun _ => yes) ((fun x b _ => x 0 == b 0) <$> d),
     fun _ => discard <| Exchange.checkedMessage Exchange.memoryAttester
       (pure fun ok => Thunk.pure fun _ : Fin 1 => ok) (pure fun b _ => b 0)]
  Exchange.checkpoint
  let _ ← Exchange.publish (pure fun _ => yes)

private def inspect (i : Nat) (input report stop : Bool) :=
  let a := Exchange.build composed
  let P : Program Op 1 := .send 0 (.send 0 (.receive .challenge
    (.send 0 (.receive .challenge (.send 0 (.send 0 .halt))))))
  let t : Properties.RunInputs (fun _ => Bool) 1 :=
    { initial := publicBit input, fresh := localBits, coins := fun _ => bit false
      input := fun p _ => p != Exchange.memoryAttester || report
      reply := fun k => if stop && k.id + 1 == a.messages.size then none else bit true k }
  let o := Properties.observe eval a Exchange.parties i P t
  (o.verdict, o.actual.map fun c => c.1.outputCount)

-- One gate feeds four sends, then five. A late abort leaves the first
-- verdict intact. A failed report and an unexplained positive differ.
#guard inspect 0 true true false == (some true,some 4)
#guard inspect 1 true true false == (some true,some 5)
#guard inspect 0 true true true == (some true,some 4)
#guard inspect 1 true true true == (none,none)
#guard inspect 0 true false false == (some false,some 4)
#guard inspect 0 false true false == (some true,none)
#guard inspect 2 true true false == (none,none)

-- The verifier obtains the same answer. Replay counts the sends in the final schedule.
#guard
  let pair := Exchange.build (Exchange.parallel put put)
  let t : Properties.RunInputs (fun _ => Unit) 1 :=
    { initial := publicBit false, fresh := localBits, coins := fun _ => bit false
      input := fun _ _ => (), reply := bit false }
  let inspect := fun schedule program =>
    let o := Properties.observe eval schedule [prover, verifier] 0 program t
    (o.verdict, o.actual.map fun c => c.1.outputCount)
  let once : Program Op 1 := .send 0 .halt
  inspect pair (.send 0 once) == (some true, some 2) &&
    inspect pair.share once == (some true, some 1) && inspect pair once == (some true, none)

private def packets (t : Nat) (challenge answer : Bool) : Exchange.History :=
  [⟨⟨⟨0,1⟩,0,verifier,[prover]⟩,some fun _ => challenge⟩,
   ⟨⟨⟨1,1⟩,t,prover,[verifier]⟩,some fun _ => answer⟩]

/-- On a serial transcript P can echo the coin. On a simultaneous one
    it can only send its initial bit before receiving the coin. -/
theorem timing (b : Bool) :
    (replay eval echo (publicBit false) localBits later (packets 1 b b)).isSome = true ∧
    (replay eval echo (publicBit false) localBits together (packets 0 b b)).isSome = false ∧
    (replay eval guess (publicBit false) localBits together (packets 0 b true)).isSome = false ∧
    (replay eval guess (publicBit false) localBits together (packets 0 b false)).isSome = true := by
  cases b <;> exact ⟨rfl,rfl,rfl,rfl⟩

-- Check the same cases with the runtime generating the transcript.
#guard [false,true].all fun b =>
  checkReply echo later false b b && !checkReply echo together false b b &&
  !checkReply guess together false b true && checkReply guess together false b false &&
  checkReply guess together b b b

section
open Exchange

-- The reference prover always guesses zero. A different prover can
-- commit to one. It must open that very bit, and it cannot supply the coin.
private def guessing : Build (fun _ => Unit) "issuer" Unit := do
  let coin := challenge "issuer" ["player"] 1
  let guess := message "player" ["issuer"] (pure fun _ => Thunk.pure fun _ : Fin 1 => false)
  let same ← parallelWith (fun c g => (fun x y _ => x 0 == y 0) <$> c <*> g) coin guess
  check same

#guard
  let p := build guessing
  let commit : Commitment Unit 1 := fun _ {n} v _ _ => if h : 0 < n then v ⟨0,h⟩ else false
  (Recursion.hide (J := fun _ => Unit) "player" p commit).toOption.any fun hide =>
    let q : Protocol (fun _ => Unit) verifier := build (hide prover (pure fun x _ => x)
      (fun _ _ => ()) (Recursion.disclose (J := fun _ => Unit) prover p (pure id)))
    q.messages.toList.map (fun m => (m.round,m.sender,m.recipients)) ==
      [(0,verifier,[prover]),(0,prover,[verifier]),(1,prover,[verifier])] &&
    [false,true].all fun coin => [false,true].all fun guess => [false,true].all fun opening =>
      let answer := fun (k : Key) => some (fun _ : Fin k.width => if k.id == 1 then guess else opening)
      let a := withReplies q answer
      (a.simulate [prover,verifier] (fun _ _ => ()) (fun _ _ => some fun _ => coin)).toOption.any
        fun r => r.verdict == some (guess == opening && guess == coin)

end

/-- A message elsewhere in the schedule is unavailable to P. -/
theorem private_send (b : Bool) :
    let route := fun (dest : String) => Exchange.build (I := fun _ => Unit) (v := verifier) do
      let _ ← Exchange.message verifier [dest] (pure fun _ => (.pure fun _ : Fin 1 => b))
    let msg := fun (dest : String) =>
      (⟨⟨⟨0,1⟩,0,verifier,[dest]⟩, some fun _ => b⟩ : Exchange.Packet)
    events (rounds (route "memory") [msg "memory"]) localBits = [] ∧
    events (rounds (route prover) [msg prover]) localBits =
      [.deliver (.message verifier) b] := ⟨rfl,rfl⟩

private def consume : Program Op 1 :=
  .receive .external (.receive .randomness (.compute .add (fun i => i.succ) (.send 3 (.send 3 .halt))))

/-- Local fresh inputs precede sends. Repeated outputs count twice. -/
theorem fresh (a b : Bool) :
    let twice := Exchange.build (I := fun _ => Unit) (v := verifier) do
      let _ ← Exchange.publish (pure fun _ => .pure fun _ : Fin 2 => false)
    let answer := (⟨⟨⟨0,2⟩,0,prover,[verifier]⟩, some fun _ => xor a b⟩ : Exchange.Packet)
    (replay eval consume (publicBit false) (fun _ => [.external a,.coin b]) twice [answer]).isSome = true ∧
    (replay eval consume (publicBit false) (fun _ => [.external a,.external b]) twice [answer]).isSome = false := by
  cases a <;> cases b <;> exact ⟨rfl,rfl⟩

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

/-- The timing rule cannot give independence. A setup source correlated
    with a future challenge suffices for a perfect simultaneous guess. -/
theorem correlated_setup (b : Bool) :
    (replay eval guess (fun _ => (.privateInput,b)) localBits together
      (packets 0 b b)).isSome = true := by
  cases b <;> rfl

end Verity.Example.Programs
