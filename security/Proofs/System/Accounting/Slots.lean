module

public import Definitions.Model.Amounts
public import Proofs.Model.Argument
public import Proofs.Core.Game.Prob
public import Proofs.ResourceAccounting.Actual.Outside
public import Proofs.ResourceAccounting.Actual.Device
public import Proofs.Pous.Period
import Proofs.Pouw.PerRunJoint
import Proofs.Pouw.Prob
public import Proofs.Core.Game.Flip

/-!
# The capacity audit's guarantee is soundness for its amount

The capacity audit's per-run guarantee is soundness for its amount (`Verity.Sound`), at the run of the audits'
coins, one uniform coin (`Game.draw`). At each coin the computation is a run of the actual-circuit model, its
declared circuit's gates those charged to an account of the audit's, and the joint audit's schedule is the one the
run induces on the device (`Actual.Run.schedule`). The statement is a slot, what the audit's guarantee gives of the
machines' gates, and holds at any frame, at a window that is the audit's window on the audit's device. Work and
bandwidth have none: PoUW's and PoUB's guarantees are in their own games and reach the run by their ties
(`PouwWorkRun`, `PoubDeliveredRun`).

* `held_slot`: the capacity audit's guarantee at certificate `S` over one tick is soundness for `HeldAtLeast` at
  `⌈S⌉`, at a window whose cut is the end of that tick: the schedule charges the capacity account what the device
  holds there (`mem_le_state`). `pous_slot` is PoUS's period, from `periodCapacity`.

`held_le_state` takes the schedule's charge to the run: the capacity account's charge over one tick is held on the
device at the end of it.
-/

@[expose] public section

namespace Slowdown.SecurityProofs

open Verity ResourceAccounting ResourceAccounting.SecurityProofs.Actual Finset Slowdown.Security

open scoped ENNReal

section Audit

variable {L : Type*} {ι α E ΩW ΩQ ΩS : Type} [Fintype α] [DecidableEq α] {d : Device ι} (r : Run d α ΩW ΩQ ΩS)
  (ρ : ΩW × ΩQ × ΩS → Actual.Run L) (usage : ∀ ω, Usage (ρ ω).A E) (θ : ∀ ω, Finset (Fin (ρ ω).A.N))
  (hθ : ∀ ω, ∀ a ∈ θ ω, (ρ ω).A.isInput a = true) (acct : ∀ ω, Fin (ρ ω).A.N → α)

/-- **The computation at the coins `ω`**: the run `ρ ω` with its usage and registered inputs, its declared circuit's
gates those charged to the account of the resource `res`. -/
abbrev computation (res : Resource) (ω : ΩW × ΩQ × ΩS) : Computation L E :=
  ⟨ρ ω, usage ω, θ ω, hθ ω, univ.filter fun g => acct ω g = r.acct res⟩

variable [DecidableEq L] (chip mem : Finset L) (cls : ∀ ω, Fin (ρ ω).A.N → Option OpClass) (hbm : E × L)
  (side : ι → E × L)

/-- What the capacity audit charges its account over the one tick `c` is held on the device at the end of that tick
(`mem_le_state`). -/
theorem held_le_state {c : ℕ} (hwin : r.win .capacity = ⟨c, 1⟩) (ω : ΩW × ΩQ × ΩS)
    (hsched : r.schedule ω = (ρ ω).schedule chip mem (cls ω) (acct ω) (usage ω).link hbm side) :
    r.held ω ≤ (ρ ω).A.width ((ρ ω).state (chip ∪ mem) (c + 1) ∩
      univ.filter fun g => acct ω g = r.acct .capacity) := by
  rw [Run.held, hsched, hwin, Schedule.held]
  change ∑ τ ∈ Finset.Ico c (c + 1), _ ≤ _
  rw [Nat.Ico_succ_singleton, sum_singleton]
  convert mem_le_state (ρ ω) chip mem (cls ω) (acct ω) (usage ω).link hbm side c (r.acct .capacity)

section Slots

open scoped ENNReal

variable [Fintype ΩW] [Fintype ΩQ] [Fintype ΩS] [Nonempty ΩW] [Nonempty ΩQ] [Nonempty ΩS] (F : Frame L)
  (i : Fin F.n) (j : Fin F.cuts.J)

/-- **Memory's slot, filled by the capacity audit.** The capacity audit's window is the one tick `c`, the window's
cut is the end of that tick on the device `chip ∪ mem`, and the declared circuit's gates are those of an account
`res` the capacity audit charges. Where the capacity audit has its per-run guarantee at certificate `S` and error
`ε`, it is sound for `HeldAtLeast` at `⌈S⌉` with error `ε`. -/
theorem held_slot (res : Resource) (hres : r.acct res = r.acct .capacity) (hserver : F.server i = chip ∪ mem)
    {c : ℕ} (hwin : r.win .capacity = ⟨c, 1⟩) (hcut : F.cuts.τ j.castSucc = c + 1)
    (hsched : ∀ ω, r.schedule ω = (ρ ω).schedule chip mem (cls ω) (acct ω) (usage ω).link hbm side) {S ε : ℝ}
    (hsound : r.CapacitySoundPerRun S ε) :
    Sound (Game.draw (ΩW × ΩQ × ΩS)) (r.accepts .capacity)
      (fun ω => computation r ρ usage θ hθ acct res ω ∈ HeldAtLeast F i j ⌈S⌉₊) (ENNReal.ofReal ε) := by
  refine sound_flip_of_pr ((Pouw.pr_mono fun ω hω => ⟨hω.1, lt_of_not_ge fun hge => hω.2 ?_⟩).trans
    (r.pr_capacityLt_le hsound))
  have hx : ⌈S⌉₊ ≤ r.held ω := Nat.ceil_le.2 (by
    rw [hwin] at hge
    simpa using hge)
  refine hx.trans ((held_le_state r ρ usage acct chip mem cls hbm side hwin ω (hsched ω)).trans (le_of_eq ?_))
  change _ = (ρ ω).A.width ((ρ ω).state (F.server i) (F.cuts.τ j.castSucc) ∩
    univ.filter fun g => acct ω g = r.acct res)
  rw [hserver, hcut, hres]

end Slots

end Audit

section Capacity

variable {L : Type*} {E : Type} [DecidableEq L] (chip mem : Finset L) (c : ℕ)

variable {ι α ΩW ΩQ ΩS : Type} [Fintype α] [DecidableEq α] [Fintype ΩW] [Fintype ΩQ] [Fintype ΩS] [Nonempty ΩW]
  [Nonempty ΩQ] {d : Device ι} (r : Run d α ΩW ΩQ ΩS) (ρ : ΩW × ΩQ × ΩS → Actual.Run L)
  (usage : ∀ ω, Usage (ρ ω).A E) (θ : ∀ ω, Finset (Fin (ρ ω).A.N))
  (hθ : ∀ ω, ∀ a ∈ θ ω, (ρ ω).A.isInput a = true)
  (cls : ∀ ω, Fin (ρ ω).A.N → Option OpClass) (acct : ∀ ω, Fin (ρ ω).A.N → α)

open Pous Pous.EndToEnd PousVerifier PousVerifier.Properties Pous.Period in
set_option exponentiation.threshold 20000 in
/-- **Memory's slot at PoUS's period**: `held_slot` at PoUS's per-period guarantee
(`Pous.Period.SecurityProofs.periodCapacity`), under P2's security in the ring model at `(D, K, R)`, for a prover
strategy under the device model whose session is the tick `c`, a capacity verdict that is the verifier's whole
decision outside a break, any certificate `S` that with the chip's state and what the links carry in a round is at
most `S₀`, and the error `δ + ε_max`. -/
theorem pous_slot [Fintype ι] {D K R : ℕ} (hP : Pous.P2.Assumptions.P2RingAuditSecure D K R)
    [Nonempty ((ringRO (2 ^ 19) 16448 (2 ^ 16448 - 21065)).Ω × HmCoins × Streams)]
    (r : Run d α ΩW ΩQ ((ringRO (2 ^ 19) 16448 (2 ^ 16448 - 21065)).Ω × HmCoins × Streams))
    (ρ : ΩW × ΩQ × ((ringRO (2 ^ 19) 16448 (2 ^ 16448 - 21065)).Ω × HmCoins × Streams) → Actual.Run L)
    (usage : ∀ ω, Usage (ρ ω).A E) (θ : ∀ ω, Finset (Fin (ρ ω).A.N))
    (hθ : ∀ ω, ∀ a ∈ θ ω, (ρ ω).A.isInput a = true) (cls : ∀ ω, Fin (ρ ω).A.N → Option OpClass)
    (acct : ∀ ω, Fin (ρ ω).A.N → α) (P : Audits ΩW ΩQ) (τ : Strategy ΩW ΩQ) (round : ℕ) (S : ℝ)
    (hdev : DeviceModel r P τ D K R round) (hinst : Instantiates P τ)
    (hS : S + d.chip + ((∑ i, d.cap i * round : ℕ) : ℝ) ≤ Pous.EndToEnd.S)
    (hv : ∀ ω, r.accepts .capacity ω → P.Accepts ω ∧ ¬ P.Break ω) (F : Frame L) (i : Fin F.n)
    (j : Fin F.cuts.J) (res : Resource) (hres : r.acct res = r.acct .capacity)
    (hserver : F.server i = chip ∪ mem) (hwin : r.win .capacity = ⟨c, 1⟩)
    (hcut : F.cuts.τ j.castSucc = c + 1) (hbm : E × L) (side : ι → E × L)
    (hsched : ∀ ω, r.schedule ω = (ρ ω).schedule chip mem (cls ω) (acct ω) (usage ω).link hbm side) :
    Sound (Game.draw (ΩW × ΩQ × ((ringRO (2 ^ 19) 16448 (2 ^ 16448 - 21065)).Ω × HmCoins × Streams)))
      (r.accepts .capacity) (fun ω => computation r ρ usage θ hθ acct res ω ∈ HeldAtLeast F i j ⌈S⌉₊)
      (ENNReal.ofReal ((Params.δ : ℝ) + Params.εMax.toReal)) :=
  held_slot r ρ usage θ hθ acct chip mem cls hbm side F i j res hres hserver hwin hcut hsched
    (Pous.Period.SecurityProofs.periodCapacity D K R hP ι α ΩW ΩQ d r P τ round S hdev hinst (by
      rw [hwin]
      simpa using hS) hv).1

end Capacity

end Slowdown.SecurityProofs
