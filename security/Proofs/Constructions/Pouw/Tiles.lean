import Proofs.Constructions.Pouw.Graph
import Proofs.Constructions.Pouw.Published
import Proofs.Constructions.Pouw.Tied

/-!
# PoUW, the good tiles: what an accepted run of the graph says of the ticket's tiles

A ticket under a salt lays out audit tiles (`cells`). Two challenges stay apart:

* the **salt** enters every tile's equation: a tile's noise is SHA-512's stream on the salt, its fixed operand's root and,
  for an activation row, the row's digest;
* the **sample** tests the tiles: it is drawn after the ticket (`TicketFirst`), and `sound_credit_of_ticketFirst` bounds,
  over it, the chance that a run publishes more than the good tiles' work.

Everything here is at one salt, for every salt: nothing reads how the ticket varies with the salt.
-/

set_option autoImplicit false

namespace Verity.Constructions.Pouw

open PouwVerifier.PearlPlus Properties.Pouw.PearlPlus
open _root_.Pouw (pr)
open _root_.Pouw.PearlPlus.Sample

variable {B : Boundary} {P : Params} {select : Rounds.Message → Option Declaration}

/-- **The ticket precedes the sample**: the accepted runs `runs` of one prover, which differ in the sample alone, have one
declaration, one salt and one ticket. The graph sends the ticket before it draws the sample (`Transcript.log`), so a
prover whose reply is a function of what it has read meets this (`Strategy.ticketFirst`). -/
def TicketFirst (runs : AcceptedRun B P select → Prop) : Prop :=
  ∀ r r', runs r → runs r' → r.transcript.declaration = r'.transcript.declaration ∧
    r.transcript.salt = r'.transcript.salt ∧ r.transcript.ticket = r'.transcript.ticket

variable {runs : AcceptedRun B P select → Prop} {r r' : AcceptedRun B P select}

theorem TicketFirst.declared (h : TicketFirst runs) (hr : runs r) (hr' : runs r') : r.declared = r'.declared :=
  Option.some.inj (r.selected.symm.trans (((h r r' hr hr').1 ▸ rfl : select r.transcript.declaration =
    select r'.transcript.declaration).trans r'.selected))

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
    first
      | rfl
      | (simp [get?, Lean.Json.mkObj]; done)
      | (simp [get?, Lean.Json.mkObj, Std.TreeMap.Raw.get?_insert]; done)
  unfold wVersion
  rw [h]
  cases get? w "window" <;> rfl

/-- **The declaration's part**: a run whose declaration's record states version 2 has each fixed operand one, at the
root the declaration registers. -/
theorem AcceptedRun.oneOperand (r : AcceptedRun B P select) {w : Lean.Json} (hw : r.declared.window = some w)
    (version : wVersion w = .ok W_VERSION) : OneOperand r.passes :=
  oneOperand_of_tie r.decoded.planned
    (show r.input.tie = some (windowOf w r.decoded.coins r.decoded.manifests r.declared.rounds) by
      simp [AcceptedRun.input, inputOf, hw])
    ((wVersion_windowOf ..).trans version)

/-- **The published number, for any set of runs with one ticket.** `runs` are one prover's accepted runs at one
declaration and one salt, and `r₀` any one of them, its fixed operands one each. Over a uniform sample, a run publishes
more than `1 − 1/400` of the multiply-accumulates of the ticket's good tiles (`CreditClaim`), good at the values the
runs' openings show, with probability at most `DELTA` (1/100), or two of the prover's openings collide (`Rewound`). -/
theorem sound_credit_of_ticketFirst {Q R S : Type} (H : Q → R) (s : S) (first : TicketFirst runs)
    {r₀ : AcceptedRun B P select} (h₀ : runs r₀) (one : OneOperand r₀.passes) :
    pr (fun c : Sample r₀.passes P.draws => ∃ r n, runs r ∧ r.Published c n ∧
        ¬ CreditClaim (fun _ : S => runSalt r₀.passes) (runRoot r₀.passes) H s r₀.passes
          (answers runs r₀.passes P.draws).workload (answers runs r₀.passes P.draws).trace n) ≤ (DELTA : ℝ) ∨
      Rewound (answers runs r₀.passes P.draws) := by
  refine (published_answers (answers runs r₀.passes P.draws) H s fun _ _ _ _ _ _ _ => one).imp_left
    (le_trans (_root_.Pouw.pr_mono ?_))
  rintro c ⟨r, n, hr, ⟨hpub, hpicks⟩, hn⟩
  exact ⟨n, r.input, r.opener, ⟨r, hr, rfl, rfl⟩,
    ⟨r.decoded.plan, r.decoded.planned, rfl, first.passes hr h₀, hpub, hpicks⟩, hn⟩

end Verity.Constructions.Pouw
