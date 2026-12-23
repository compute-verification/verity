import Proofs.Constructions.Policy.Sound
import security.Proofs.Protocols.Composition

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

/-- **An accepted run read a declaration that satisfies the relation**, on every run: Core's layout of the period
names the position `l.d` of the declaration every check received. -/
theorem sound_of_run {I : Inputs} {n : ℕ} {Op : ℕ → Type} {p v : Party} {g : Protocol I} {decl : Rounds.Graph I 0}
    {proof : Rounds.Graph I 1} {accounting : List (Rounds.Graph I 1)}
    {read : Message → Option (Params × Commitment × Evidence)}
    (built : (Rounds.period v decl (onMessage read) proof accounting).bind Rounds.lower = .ok g)
    (eval : ∀ {k}, Op k → Bits k → Bool) (P : Program Op n) (t : Properties.RunInputs I n)
    (yes : (Properties.observe eval g p v 0 P t).verdict = some true) :
    ∃ (l : Rounds.Layout g v decl (Rounds.policyCheck v (onMessage read) :: proof :: accounting)) (m : _) (d : Message)
      (q : Params) (c : Commitment) (e : Evidence),
      Program.play g p t.input t.reply = .ok m ∧ m[l.d]?.join = some d ∧ read d = some (q, c, e) ∧
      ∀ (l : Limits) (r : RegisteredCircuit), l.FixedIn q → Declares q e r → (∀ g, r.D.w g ≤ l.width) →
        (statement l r).Holds (division l r) := by
  obtain ⟨l⟩ := Rounds.period_layout built
  obtain ⟨m, d, ran, hd, ok, -⟩ := l.accepted eval P t yes
  obtain ⟨⟨q, c, e⟩, hr, ok⟩ := (Option.any_eq_true _ _).1 ok
  exact ⟨l, m, d, q, c, e, ran, hd, hr, fun _ _ fixed decl wide => sound ok fixed decl wide⟩

end Verity.Constructions.Policy
