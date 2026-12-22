import Proofs.Constructions.Policy.Sound
import security.Proofs.Routing

/-!
# The check inside Core's period

The only file that mentions Core's rounds: the deployed check as `Rounds.period`'s `policy` argument, and what an
accepted run of the period then holds of the declaration it read.
-/

set_option autoImplicit false

namespace Verity.Constructions.Policy

open Rounds (Protocol Party Inputs Message)
open InferenceOnlyVerifier.Protocol (Params Commitment Evidence)

/-- The check on a declaration message, under the period's own reading of a message as a case. -/
def onMessage (read : Message → Option (Params × Commitment × Evidence)) (m : Message) : Bool :=
  (read m).any fun x => accepts x.1 x.2.1 x.2.2

/-- **An accepted run read a declaration that satisfies the relation**, on every run. -/
theorem sound_of_run {I : Inputs} {n : ℕ} {Op : ℕ → Type} {p v : Party} {a b whole proof : Protocol I}
    {accounting : List (Protocol I)} {read : Message → Option (Params × Commitment × Evidence)}
    (built : Rounds.checks v a (onMessage read) proof accounting = .ok b) (joined : b.conjunction v = .ok whole)
    (other : v ≠ p) (eval : ∀ {k}, Op k → Bits k → Bool) (P : Program Op n) (t : Properties.RunInputs I n)
    (yes : (Properties.observe eval whole p v 0 P t).verdict = some true) :
    ∃ m d q c e, Program.play whole p t.input t.reply = .ok m ∧ m[a.plug 1 0]?.join = some d ∧
      read d = some (q, c, e) ∧
      ∀ (l : Limits) (r : RegisteredCircuit), l.FixedIn q → Declares q e r → (∀ g, r.D.w g ≤ l.width) →
        (statement l r).Holds (division l r) := by
  obtain ⟨m, ran, agree⟩ := Properties.children_true built joined eval P t yes
  have one := agree (k := 0) (g := [Rounds.verdict v [0] (fun xs => xs.head?.any (onMessage read))]) rfl 0
    (by simp [Rounds.Protocol.outputs, Rounds.verdict])
  obtain ⟨d, hd, ok⟩ := Properties.policy_true built joined t ran other one
  obtain ⟨⟨q, c, e⟩, hr, ok⟩ := (Option.any_eq_true _ _).1 ok
  exact ⟨m, d, q, c, e, ran, hd, hr, fun _ _ fixed decl wide => sound ok fixed decl wide⟩

end Verity.Constructions.Policy
