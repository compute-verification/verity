import security.Proofs.Causality
import security.Proofs.Computation
import security.Proofs.Examples.Boolean

set_option autoImplicit false
namespace Verity.Example.Programs
open Program Party Binary

private def publicBit (b : Bool) : Fin 1 → Initial × Bool := fun _ => (.publicInput,b)
private def localBits (_ : Nat) : List Fresh := []
private def put := Protocol.send (X := Done) (O := Done) prover verifier 1 (fun _ => .pure fun _ => false)
private def coin := Protocol.challenge (X := Done) (O := Done) 1
private def together := put.parallel coin
private def later := coin.andThen (Protocol.send prover verifier 1 (fun _ => .pure fun _ => false))
private def echo : Program Op 1 := .receive .challenge (.send 1 .halt)
private def guess : Program Op 1 := .send 0 (.receive .challenge .halt)
private def bit (b : Bool) : Message 1 := .pure (fun _ => b)

/-- Receiving the challenge then replying is possible only in the serial order.
    The reference sends zero. This implementation also sends one. -/
theorem timing (b : Bool) :
    (replay eval echo (publicBit false) localBits later (fun _ => b, bit b)).isSome = true ∧
    (replay eval echo (publicBit false) localBits together (bit b, fun _ => b)).isSome = false ∧
    (replay eval guess (publicBit false) localBits together (bit true, fun _ => b)).isSome = false ∧
    (replay eval guess (publicBit false) localBits together (bit false, fun _ => b)).isSome = true := by
  cases b <;> exact ⟨rfl,rfl,rfl,rfl⟩

/-- An actual transcript. No reference sending function for P is
    invoked. The verifier uses its prescribed tape, even for a one. -/
theorem realized (b : Bool) :
    ∃ q, Realizes eval echo (publicBit false) localBits later
      (fun _ _ => ()) (fun _ => b,()) (fun _ => b,bit b) q := by
  have ok := (timing b).1
  cases e : replay eval echo (publicBit false) localBits later (fun _ => b,bit b) with
  | none => rw [e] at ok; contradiction
  | some q =>
    refine ⟨q,e,?_⟩
    intro p other
    exact ⟨fun _ => rfl,fun h => (other h).elim⟩

/-- A message elsewhere in the schedule is unavailable to P. -/
theorem private_send (b : Bool) :
    events (rounds (.send verifier [.attester 0] 1) (bit b)) localBits = [] ∧
    events (rounds (.send verifier [prover] 1) (bit b)) localBits =
      [.deliver (.message verifier) b] := ⟨rfl,rfl⟩

private def consume : Program Op 1 :=
  .receive .external (.receive .randomness (.compute .add (fun i => i.succ) (.send 3 (.send 3 .halt))))

private def two := Protocol.send (X := Done) (O := Done) prover verifier 2 (fun _ => .pure fun _ => false)

/-- Local fresh inputs precede sends. Repeated outputs count twice.
    A missing coin cannot be supplied by another external input. -/
theorem fresh (a b : Bool) :
    let answer : Message 2 := .pure fun _ => xor a b
    (replay eval consume (publicBit false) (fun _ => [.external a,.coin b]) two answer).isSome = true ∧
    (replay eval consume (publicBit false) (fun _ => [.external a,.external b]) two answer).isSome = false := by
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
      (bit b,fun _ => b)).isSome = true := by
  cases b <;> rfl

end Verity.Example.Programs
