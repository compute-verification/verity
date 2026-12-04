module

public import Definitions.System.Accounting.Audit
public import Definitions.Model.Amounts
public import Definitions.Model.Hardware
public import Definitions.Pouw.PerRun
public import Definitions.Poub.BandwidthAudit

/-!
# Memory: the bits of the declared circuit held and delivered (trusted)

Two audits establish memory's amounts, each at a window that is its own.

* The capacity audit (PoUS) establishes the bits held. Its window is one tick, and at a window of the frame whose cut
  is the end of that tick the server holds at least `⌈S⌉` bits of the declared circuit's gates (`Audited.held`).
  `MemoryHeld`: it enforces that with the error of its per-run guarantee
  (`ResourceAccounting.Run.CapacitySoundPerRun`). PoUS's period has that guarantee
  (`Properties.Pous.Period.PeriodCapacity`), stated over the verifier's code in the properties tree.
* The bandwidth audit (PoUB) establishes the bits delivered. On the chip alone, over its window, the links deliver to
  the chip at least `⌈Q⌉` bits of the declared circuit's gates (`Audited.delivered`). `MemoryDelivered`: it enforces
  that with the error of its per-run guarantee (`ResourceAccounting.Run.BandwidthSoundPerRun`), on a hardware whose
  links every run is within (`DeliveredWithin`). It is the one accounting statement that reads a hardware, and of
  it only where each link ends.
  `PoubDelivered`: PoUB's audit does, at the certificate `k b − S_chip − c − G b − λ` and the error
  `((k − 1)/N)^s + s/2^h + C(q, k)/2^λ`.

`MemoryHeldRun` and `MemoryDeliveredRun` are the two over a run with messages (`Verity.Interaction`), the audit a
verdict and an amount read off the verifier's output, where the run against each program is an audited run with the
audit's per-run guarantee (`CapacityAudited`, `BandwidthAudited`, `AuditOver`). `MemoryRegisteredRun`: where the
gates the capacity audit charges are registered inputs (`RegisteredAudited`), it enforces the bits of the registered
inputs held (`registeredHeld`, `RegisteredHeldAtLeast`), which with the hardware's memory bound what the server
carries outside them (`MemoryAccounted`). The capacity audit's tick is the one before the cut, so a cut at tick 0 has
none: `RegisteredHeldAudited` is `RegisteredAudited` at a cut a tick comes before, and at tick 0 the premise that
the audit enforces the registered inputs held.
-/

@[expose] public section

namespace Slowdown.Security.Audited

open Verity ResourceAccounting Finset

variable {L : Type*} {E ι α ΩW ΩQ ΩS : Type} [Fintype α] [DecidableEq α] [DecidableEq L] {d : Device ι}
  (au : Audited L E d α ΩW ΩQ ΩS)

/-- **The capacity audit at window `(i, j)`**, at certificate `S` and error `ε`: the window's server holds at least
`⌈S⌉` bits of the declared circuit's gates at the cut that opens the window. -/
def held (F : Frame L) (i : Fin F.n) (j : Fin F.cuts.J) (S ε : ℝ) : Narrowing (ΩW × ΩQ × ΩS) (Computation L E) :=
  au.narrowing .capacity (fun _ => HeldAtLeast F i j ⌈S⌉₊) ε

/-- **The bandwidth audit at window `(i, j)`**, at certificate `Q` and error `ε`: during the window the links
deliver to its server at least `⌈Q⌉` bits of the declared circuit's gates. -/
def delivered (F : Frame L) (i : Fin F.n) (j : Fin F.cuts.J) (Q ε : ℝ) :
    Narrowing (ΩW × ΩQ × ΩS) (Computation L E) :=
  au.narrowing .bandwidth (fun _ => DeliveredAtLeast F i j ⌈Q⌉₊) ε

end Slowdown.Security.Audited

namespace Slowdown.Security

open Verity ResourceAccounting

universe v

variable {L : Type*} {E α₀ : Type} [DecidableEq L] (I : Interaction.{_, v} α₀ (Computation L E)) (F : Frame L)
  (i : Fin F.n) (j : Fin F.cuts.J)

/-- **The run is audited for capacity at window `(i, j)`.** For every program `P` the run against it is an audited
run `au` (its coins the run's, its computation `P`'s circuit), with `MemoryHeld`'s premises on it and the capacity
audit's per-run guarantee at certificate `S` and error `ε`, which accepts wherever the verifier's verdict does and
whose amount `⌈S⌉` is at least the amount the verifier reads. -/
def CapacityAudited (verdict : α₀ → Prop) (amount : α₀ → ℕ) (ε : ℝ) : Prop :=
  ∀ P, ∃ (ι α ΩW ΩQ ΩS : Type) (_ : Fintype α) (_ : DecidableEq α) (_ : Fintype ΩW) (_ : Fintype ΩQ)
      (_ : Fintype ΩS) (_ : Nonempty ΩW) (_ : Nonempty ΩQ) (_ : Nonempty ΩS) (d : Device ι)
      (au : Audited L E d α ΩW ΩQ ΩS) (out : ΩW × ΩQ × ΩS → α₀) (res : Resource) (c : ℕ) (S : ℝ),
    I.AtCoins P out ∧ (∀ ω, I.circuit P (out ω) = au.computation res ω) ∧
      (∀ ω, verdict (out ω) → au.audit.accepts .capacity ω) ∧ (∀ ω, amount (out ω) ≤ ⌈S⌉₊) ∧
      au.audit.acct res = au.audit.acct .capacity ∧ F.server i = au.chip ∪ au.mem ∧
      au.audit.win .capacity = ⟨c, 1⟩ ∧ F.cuts.τ j.castSucc = c + 1 ∧ au.audit.CapacitySoundPerRun S ε

/-- **The run's registered inputs are audited for capacity at window `(i, j)`.** As `CapacityAudited`, with the
gates the capacity audit charges registered inputs, whatever account the declared circuit's gates are charged to:
what the audit proves held is the registered inputs. -/
def RegisteredAudited (verdict : α₀ → Prop) (amount : α₀ → ℕ) (ε : ℝ) : Prop :=
  ∀ P, ∃ (ι α ΩW ΩQ ΩS : Type) (_ : Fintype α) (_ : DecidableEq α) (_ : Fintype ΩW) (_ : Fintype ΩQ)
      (_ : Fintype ΩS) (_ : Nonempty ΩW) (_ : Nonempty ΩQ) (_ : Nonempty ΩS) (d : Device ι)
      (au : Audited L E d α ΩW ΩQ ΩS) (out : ΩW × ΩQ × ΩS → α₀) (res : Resource) (c : ℕ) (S : ℝ),
    I.AtCoins P out ∧ (∀ ω, I.circuit P (out ω) = au.computation res ω) ∧
      (∀ ω, verdict (out ω) → au.audit.accepts .capacity ω) ∧ (∀ ω, amount (out ω) ≤ ⌈S⌉₊) ∧
      (∀ ω g, au.acct ω g = au.audit.acct .capacity → g ∈ au.registered ω) ∧ F.server i = au.chip ∪ au.mem ∧
      au.audit.win .capacity = ⟨c, 1⟩ ∧ F.cuts.τ j.castSucc = c + 1 ∧ au.audit.CapacitySoundPerRun S ε

/-- **The capacity audit of the registered inputs at window `(i, j)`'s cut**, with the verdict `verdict` and the
error `error`: the window's server holds at least `amount a` bits of the registered inputs at the cut. -/
def registeredHeld (verdict : α₀ → Prop) (amount : α₀ → ℕ) (error : ENNReal) : Narrowing α₀ (Computation L E) :=
  ⟨verdict, fun a => RegisteredHeldAtLeast F i j (amount a), error⟩

/-- **The registered inputs held are audited at the cut that opens window `(i, j)`.** The capacity audit's tick is
the one before the cut. Where a tick of the run comes before the cut, the run's registered inputs are audited for
capacity there (`RegisteredAudited`). No tick of the run comes before a cut at tick 0, which the cut that opens a
frame's first window is: there the audit is the one that closed the monitoring period before, and that it enforces
the registered inputs held (`registeredHeld`) is the premise. -/
def RegisteredHeldAudited (verdict : α₀ → Prop) (amount : α₀ → ℕ) (ε : ℝ) : Prop :=
  (0 < F.cuts.τ j.castSucc → RegisteredAudited I F i j verdict amount ε) ∧
    (F.cuts.τ j.castSucc = 0 → (registeredHeld F i j verdict amount (ENNReal.ofReal ε)).Enforces I)

/-- **The run is audited for bandwidth at window `(i, j)`** on the hardware `hw`. For every program `P` the run
against it is an audited run `au` (its coins the run's, its computation `P`'s circuit, the declared circuit's gates
those charged to the bandwidth account), with `MemoryDelivered`'s premises on it and the bandwidth audit's per-run
guarantee at certificate `Q` and error `ε`, which accepts wherever the verifier's verdict does and whose amount
`⌈Q⌉` is at least the amount the verifier reads. -/
def BandwidthAudited (hw : Hardware L E) (verdict : α₀ → Prop) (amount : α₀ → ℕ) (ε : ℝ) : Prop :=
  ∀ P, ∃ (ι α ΩW ΩQ ΩS : Type) (_ : Fintype α) (_ : DecidableEq α) (_ : Fintype ΩW) (_ : Fintype ΩQ)
      (_ : Fintype ΩS) (_ : Nonempty ΩW) (_ : Nonempty ΩQ) (_ : Nonempty ΩS) (d : Device ι)
      (au : Audited L E d α ΩW ΩQ ΩS) (out : ΩW × ΩQ × ΩS → α₀) (a n : ℕ) (Q : ℝ),
    I.AtCoins P out ∧ (∀ ω, I.circuit P (out ω) = au.computation .bandwidth ω) ∧
      (∀ ω, verdict (out ω) → au.audit.accepts .bandwidth ω) ∧ (∀ ω, amount (out ω) ≤ ⌈Q⌉₊) ∧
      F.server i = au.chip ∧ au.audit.win .bandwidth = ⟨a, n⟩ ∧ F.cuts.τ j.castSucc = a ∧
      F.cuts.τ j.succ = a + n ∧ au.hbm.2 ∈ au.chip ∧
      (∀ y, hw.ends au.hbm.1 = (y, au.hbm.2) ∨ hw.ends au.hbm.1 = (au.hbm.2, y) → y ∉ au.chip) ∧
      (∀ ω, au.computation .bandwidth ω ∈ DeliveredWithin hw) ∧ au.audit.BandwidthSoundPerRun Q ε

end Slowdown.Security

namespace Slowdown.Guarantees

open Verity ResourceAccounting Slowdown.Security

universe v

/-- **The capacity audit enforces the bits held.** The capacity audit's window is the one tick `c`, the cut that
opens window `(i, j)` is the end of that tick on the device `chip ∪ mem`, and the declared circuit's gates are those
of an account `res` the capacity audit charges. Where the capacity audit has its per-run guarantee at certificate `S`
and error `ε`, it enforces `HeldAtLeast` at `⌈S⌉` with error `ε`, at the run of the audits' coins. -/
def MemoryHeld : Prop :=
  ∀ {L : Type*} {E ι α ΩW ΩQ ΩS : Type} [Fintype α] [DecidableEq α] [DecidableEq L] [Fintype ΩW] [Fintype ΩQ]
    [Fintype ΩS] [Nonempty ΩW] [Nonempty ΩQ] [Nonempty ΩS] {d : Device ι} (au : Audited L E d α ΩW ΩQ ΩS)
    (F : Frame L) (i : Fin F.n) (j : Fin F.cuts.J) (res : Resource) (c : ℕ) (S ε : ℝ),
    au.audit.acct res = au.audit.acct .capacity → F.server i = au.chip ∪ au.mem →
    au.audit.win .capacity = ⟨c, 1⟩ → F.cuts.τ j.castSucc = c + 1 → au.audit.CapacitySoundPerRun S ε →
    (au.held F i j S ε).Enforces (au.interaction res)

/-- **The bandwidth audit enforces the bits delivered.** Window `(i, j)` is the bandwidth audit's window
`[a, a + n)` on the chip, the memory link `hbm` ends at a leaf of the chip and its other end is outside the chip on
the hardware `hw`, every run is within `hw`'s links, and the declared circuit's gates are those charged to the
bandwidth account. Where the bandwidth audit has its per-run guarantee at certificate `Q` and error `ε`, it enforces
`DeliveredAtLeast` at `⌈Q⌉` with error `ε`, at the run of the audits' coins. -/
def MemoryDelivered : Prop :=
  ∀ {L : Type*} {E ι α ΩW ΩQ ΩS : Type} [Fintype α] [DecidableEq α] [DecidableEq L] [Fintype ΩW] [Fintype ΩQ]
    [Fintype ΩS] [Nonempty ΩW] [Nonempty ΩQ] [Nonempty ΩS] {d : Device ι} (au : Audited L E d α ΩW ΩQ ΩS)
    (F : Frame L) (i : Fin F.n) (j : Fin F.cuts.J) (hw : Hardware L E) (a n : ℕ) (Q ε : ℝ),
    F.server i = au.chip → au.audit.win .bandwidth = ⟨a, n⟩ → F.cuts.τ j.castSucc = a → F.cuts.τ j.succ = a + n →
    au.hbm.2 ∈ au.chip →
    (∀ y, hw.ends au.hbm.1 = (y, au.hbm.2) ∨ hw.ends au.hbm.1 = (au.hbm.2, y) → y ∉ au.chip) →
    (∀ ω, au.computation .bandwidth ω ∈ DeliveredWithin hw) → au.audit.BandwidthSoundPerRun Q ε →
    (au.delivered F i j Q ε).Enforces (au.interaction .bandwidth)

/-- **PoUB enforces the bits delivered.** `MemoryDelivered` at the bandwidth audit's game with a store of `N` blocks
of `b` bits, `h`-bit tags, `s` sampled blocks and at most `G` regenerations (`RealizesBandwidth`): it enforces
`DeliveredAtLeast` at `⌈k b − S_chip − c − G b − λ⌉` with error `((k − 1)/N)^s + s/2^h + C(q, k)/2^λ`, `c` the side
channels' capacity over the window and `q` the device's oracle queries over it. -/
def PoubDelivered : Prop :=
  ∀ {L : Type*} {E ι α ΩW ΩS : Type} [Fintype α] [DecidableEq α] [DecidableEq L] [Fintype ι] [Fintype ΩW]
    [Fintype ΩS] [Nonempty ΩW] [Nonempty ΩS] (N b h s G k lam : ℕ) [Nonempty (BandwidthCoins N b h s)] {d : Device ι}
    (au : Audited L E d α ΩW (BandwidthCoins N b h s) ΩS) (F : Frame L) (i : Fin F.n) (j : Fin F.cuts.J)
    (hw : Hardware L E) (a n : ℕ),
    F.server i = au.chip → au.audit.win .bandwidth = ⟨a, n⟩ → F.cuts.τ j.castSucc = a → F.cuts.τ j.succ = a + n →
    au.hbm.2 ∈ au.chip →
    (∀ y, hw.ends au.hbm.1 = (y, au.hbm.2) ∨ hw.ends au.hbm.1 = (au.hbm.2, y) → y ∉ au.chip) →
    (∀ ω, au.computation .bandwidth ω ∈ DeliveredWithin hw) → 0 < N → RealizesBandwidth G au.audit →
    (au.delivered F i j
      (((k * b : ℕ) : ℝ) - d.chip - ((∑ i, d.cap i * (au.audit.win .bandwidth).len : ℕ) : ℝ) - ((G * b : ℕ) : ℝ) - lam)
      ((((k - 1 : ℕ) : ℝ) / N) ^ s + (s : ℝ) / 2 ^ h +
        (((d.rate .oracle * (au.audit.win .bandwidth).len).choose k : ℕ) : ℝ) / 2 ^ lam)).Enforces
      (au.interaction .bandwidth)

/-- **The capacity audit enforces the bits held, over a run.** At the verifier's output `a` the audit of window
`(i, j)` has the verdict `verdict a` and reads the amount `amount a`. Where the run is audited for capacity at the
window (`CapacityAudited`), the audit enforces `HeldAtLeast` at the amount the verifier reads, with error `ε`, in
the run. -/
def MemoryHeldRun : Prop :=
  ∀ {L : Type*} {E α₀ : Type} [DecidableEq L] (I : Interaction.{_, v} α₀ (Computation L E)) (F : Frame L)
    (i : Fin F.n) (j : Fin F.cuts.J) (verdict : α₀ → Prop) (amount : α₀ → ℕ) (ε : ℝ),
    CapacityAudited I F i j verdict amount ε →
      (⟨verdict, fun a => HeldAtLeast F i j (amount a), ENNReal.ofReal ε⟩ :
        Narrowing α₀ (Computation L E)).Enforces I

/-- **The capacity audit enforces the registered inputs held, over a run.** Where the run's registered inputs are
audited for capacity at the window (`RegisteredAudited`), the audit enforces `RegisteredHeldAtLeast` at the amount
the verifier reads, with error `ε`, in the run, whatever the declared circuit's gates are. -/
def MemoryRegisteredRun : Prop :=
  ∀ {L : Type*} {E α₀ : Type} [DecidableEq L] (I : Interaction.{_, v} α₀ (Computation L E)) (F : Frame L)
    (i : Fin F.n) (j : Fin F.cuts.J) (verdict : α₀ → Prop) (amount : α₀ → ℕ) (ε : ℝ),
    RegisteredAudited I F i j verdict amount ε →
      (registeredHeld F i j verdict amount (ENNReal.ofReal ε)).Enforces I

/-- **The bandwidth audit enforces the bits delivered, over a run.** At the verifier's output `a` the audit of
window `(i, j)` has the verdict `verdict a` and reads the amount `amount a`. Where the run is audited for bandwidth
at the window on the hardware `hw` (`BandwidthAudited`), the audit enforces `DeliveredAtLeast` at the amount the
verifier reads, with error `ε`, in the run. -/
def MemoryDeliveredRun : Prop :=
  ∀ {L : Type*} {E α₀ : Type} [DecidableEq L] (I : Interaction.{_, v} α₀ (Computation L E)) (F : Frame L)
    (i : Fin F.n) (j : Fin F.cuts.J) (hw : Hardware L E) (verdict : α₀ → Prop) (amount : α₀ → ℕ) (ε : ℝ),
    BandwidthAudited I F i j hw verdict amount ε →
      (⟨verdict, fun a => DeliveredAtLeast F i j (amount a), ENNReal.ofReal ε⟩ :
        Narrowing α₀ (Computation L E)).Enforces I

end Slowdown.Guarantees
