import security.Proofs.Causality
import security.Proofs.Computation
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
private def trial (P : Program Op 1) (a : Exchange.Protocol (fun _ => Unit) verifier)
    (input challenge answer : Bool) : Bool :=
  let out := (withReplies a (bit answer)).simulate [prover,verifier]
    (fun _ _ => ()) (fun _ => bit challenge)
  out.toOption.any fun r =>
    r.verdict == some true && (replay eval P (publicBit input) localBits a r.sent).isSome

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
  trial echo later false b b && !trial echo together false b b &&
  !trial guess together false b true && trial guess together false b false &&
  trial guess together b b b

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

theorem control_matters : ¬ Security.FixedBy operands result := by
  intro fixed
  have impossible : some [false] = some [true] := fixed (u := false) (v := true) rfl
  contradiction

theorem charge_control : Security.FixedBy (fun b => (operands b,b)) result :=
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
