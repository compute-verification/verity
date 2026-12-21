import security.Proofs.Examples.SaltedPeriod
import security.Definitions.Goals

/- A transparent proof can achieve its arithmetic goal and transmit a
   private operand. Fix registration, coins, device observations other
   than the measured payload, and the sampled product. Vary one input. -/
namespace Verity.Example.Disclosure
open Party Salted Security

private def commit : Commit 0 1 := Opening.encode
private def protocol := system commit (Opening.disclose (relation commit)) 2
private def left : Opening 0 := ⟨true,Fin.elim0⟩
private def reg := some (commit left).get
private def rhs (b : Bool) : Bits 4 := fun i => i == 0 && b
private def seen (b salt : Bool) : protocol.order.Seen verifier :=
  let w := prover left (rhs b) (fun _ => Fin.elim0)
  let proof := Opening.disclose (O := Obs 1) (relation commit)
  observe commit proof (senders commit proof reg w) (choices salt 0 Fin.elim0)
    (declare commit salt w).get (Memory.clocks true)

private def decision (b salt : Bool) := protocol.verify (reg,()) (seen b salt)
private def allowed (b : Bool) (τ : Bits 19) :=
  τ 0 = true ∧ τ (right 0) = b ∧ ∀ j, correct τ j

/-- For each request and both salts the concrete verifier returns one
    and the reference arithmetic has the required inputs and equations. -/
theorem useful (b : Bool) :
    Useful (fun s => decision b s = true) (trace true (rhs b)) (allowed b)
      (fun failure => ∀ s, ¬ failure s) := by
  intro s fails
  apply fails
  refine ⟨?_,rfl,?_,fun j => honest _ _ _ j⟩
  · cases b <;> cases s <;> decide +kernel
  · cases b <;> rfl

/-- For one fixed salt and auditor, take just the very first observed bit.
    Even that projection cannot be simulated from the verdict alone. -/
theorem disclosed :
    ¬ Private (Dist := Id) (fun (_ : Unit) b => (Period.messages (seen b false)).network ⟨0,by decide⟩)
      (fun _ b => decision b false) (fun _ => True) Eq := by
  intro priv
  obtain ⟨sim,_,same⟩ := priv ()
  have yes (b) : decision b false = true := by
    cases b <;> decide +kernel
  have e (b) : b = sim (decision b false) := by
    cases b <;> exact same _
  have eq := (e false).trans ((congrArg sim ((yes false).trans (yes true).symm)).trans (e true).symm)
  contradiction

end Verity.Example.Disclosure
