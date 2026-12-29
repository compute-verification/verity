import Proofs.Constructions.Pouw.Graph
import Proofs.Constructions.Pouw.Published
import Proofs.Constructions.Pouw.Tied

/-!
# PoUW, the good tiles: what an accepted run of the graph says of the ticket's tiles

A ticket under a salt lays out audit tiles (`cells`). Two challenges stay apart:

* the **salt** enters every tile's equation: a tile's noise is SHA-512's stream on the salt, its fixed operand's root and,
  for an activation row, the row's digest;
* the **sample** tests the tiles: it is drawn after the ticket (`TicketFirst`), so the runs of one ticket load the same passes
  (`TicketFirst.passes`).

Everything here is at one salt, for every salt: nothing reads how the ticket varies with the salt.
-/

set_option autoImplicit false

namespace Verity.Constructions.Pouw

open PouwVerifier.PearlPlus Properties.Pouw.PearlPlus
open _root_.Pouw.PearlPlus.Sample

variable {B : Boundary} {P : Params} {select : Rounds.Message → Option Declaration}

/-- **The ticket precedes the sample**: the accepted runs `runs` of one prover, which differ in the sample alone, have one
declaration, one salt and one ticket. The graph sends the ticket before it draws the sample (`Refines.deployedVerdict_eq`), so a
prover whose reply is a function of what it has read meets this (`TicketProver.ticketFirst`). -/
def TicketFirst (runs : AcceptedRun B P select → Prop) : Prop :=
  ∀ r r', runs r → runs r' → r.transcript.declaration = r'.transcript.declaration ∧
    r.transcript.salt = r'.transcript.salt ∧ r.transcript.ticket = r'.transcript.ticket

variable {runs : AcceptedRun B P select → Prop} {r r' : AcceptedRun B P select}

/-- **One ticket, one set of tiles**: the runs load the same passes. -/
theorem TicketFirst.passes (h : TicketFirst runs) (hr : runs r) (hr' : runs r') : r.passes = r'.passes := by
  obtain ⟨-, hs, ht⟩ := h r r' hr hr'
  have hc : r.decoded.coins = r'.decoded.coins :=
    Option.some.inj (r.decoded.salt_eq.symm.trans ((congrArg B.coins hs).trans r'.decoded.salt_eq))
  have hm : r.decoded.manifests = r'.decoded.manifests :=
    Option.some.inj (r.decoded.ticket_eq.symm.trans ((congrArg B.manifests ht).trans r'.decoded.ticket_eq))
  have e := (planMeans _ _ r.decoded.planned).2.1
  have e' := (planMeans _ _ r'.decoded.planned).2.1
  simp only [inputOf] at e e'
  rw [hc, hm] at e
  exact Except.ok.inj (e.symm.trans e')

/-- What the prover answers on each sample: the check's input and openings of some run of `runs`. -/
def answers (runs : AcceptedRun B P select → Prop) (passes : List Pass) (t : ℕ) : Answers passes t :=
  fun _ i opener => ∃ r, runs r ∧ i = r.input ∧ opener = r.opener

/-- The run `r` drew the sample `c` and published `n` multiply-accumulates. -/
def AcceptedRun.Published (r : AcceptedRun B P select) {passes : List Pass} {t : ℕ} (c : Sample passes t) (n : ℕ) :
    Prop :=
  Publishes r.input r.opener r.decoded.plan n ∧
    r.decoded.plan.picks = List.ofFn fun j => tileOf (tickets passes) (c j)

/-- The assembled record states the version its declared part states. -/
theorem wVersion_windowOf (w : Lean.Json) (coins : EpochCoins) (manifests : List Lean.Json) (rounds : Option (List ℕ)) :
    wVersion (windowOf w coins manifests rounds) = wVersion w := by
  have h : get? (windowOf w coins manifests rounds) "window" = some ((get? w "window").getD .null) := by
    unfold windowOf
    rfl
  unfold wVersion
  rw [h]
  cases get? w "window" <;> rfl

end Verity.Constructions.Pouw
