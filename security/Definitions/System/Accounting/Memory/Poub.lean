module

public import Definitions.System.Accounting.Audit
public import Definitions.Model.Amounts
public import Definitions.Model.Hardware
public import Definitions.Pouw.PerRun
public import Definitions.Poub.BandwidthAudit

/-!
# PoUB: the bits delivered to a server (trusted)

The bandwidth audit (PoUB) establishes the bits delivered, at a window that is its own. On the chip alone, over its
window, the links deliver to the chip at least `⌈Q⌉` bits of the declared circuit's gates (`Audited.delivered`).

* `MemoryDelivered`: it enforces that with the error of its per-run guarantee
  (`ResourceAccounting.Run.BandwidthSoundPerRun`), on a hardware whose links every run is within
  (`DeliveredWithin`). It is the one accounting statement that reads a hardware, and of it only where each link
  ends.
* `MemoryDeliveredRun`: the same over a run with messages (`Verity.Interaction`), the audit a verdict and an
  amount read off the verifier's output, where the run against each program is an audited run with the audit's
  per-run guarantee (`BandwidthAudited`, `AuditOver`).
* `PoubDeliveredRun`: PoUB's audit does over a run, at the certificate `k b − S_chip − c − G b − λ` and the error
  `((k − 1)/N)^s + s/2^h + C(q, k)/2^λ`. Its premise on the run holds no guarantee of the audit's (`PoubAudited`):
  the run against each program is an audited run whose bandwidth audit is PoUB's game against a device of the
  game, whose ingress the bandwidth account's reads cover.
-/

@[expose] public section

namespace Slowdown.Security.Audited

open Verity ResourceAccounting Finset

variable {L : Type*} {E ι α ΩW ΩQ ΩS : Type} [Fintype α] [DecidableEq α] [DecidableEq L] {d : Device ι}
  (au : Audited L E d α ΩW ΩQ ΩS)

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

/-- **The run is PoUB's audit of the machines at window `(i, j)`** on the hardware `hw`. For every program `P` the
run against it is an audited run `au` whose bandwidth coins are PoUB's, a store of `N` blocks of `b` bits, `h`-bit
tags and `s` sampled blocks (its coins the run's, its computation `P`'s circuit, the declared circuit's gates those
charged to the bandwidth account), with `MemoryDelivered`'s premises on it. Its bandwidth audit is the game's,
against a device of the game with the chip's state, the side channels' capacity over the window and at most `G`
regenerations, whose ingress the bandwidth account's reads from device memory cover (`RealizesBandwidth`), and its
device makes `q` oracle queries over the window. The audit accepts wherever the verifier's verdict does, and its
amount `⌈k b − S_chip − c − G b − λ⌉` is at least the amount the verifier reads. No guarantee of the audit's is
part of it. -/
def PoubAudited (hw : Hardware L E) (N b h s G k lam : ℕ) [Nonempty (BandwidthCoins N b h s)]
    (verdict : α₀ → Prop) (amount : α₀ → ℕ) (q : ℕ) : Prop :=
  ∀ P, ∃ (ι α ΩW ΩS : Type) (_ : Fintype ι) (_ : Fintype α) (_ : DecidableEq α) (_ : Fintype ΩW) (_ : Fintype ΩS)
      (_ : Nonempty ΩW) (_ : Nonempty ΩS) (d : Device ι) (au : Audited L E d α ΩW (BandwidthCoins N b h s) ΩS)
      (out : ΩW × BandwidthCoins N b h s × ΩS → α₀) (a n : ℕ),
    I.AtCoins P out ∧ (∀ ω, I.circuit P (out ω) = au.computation .bandwidth ω) ∧
      (∀ ω, verdict (out ω) → au.audit.accepts .bandwidth ω) ∧
      (∀ ω, amount (out ω) ≤ ⌈((k * b : ℕ) : ℝ) - d.chip -
        ((∑ i, d.cap i * (au.audit.win .bandwidth).len : ℕ) : ℝ) - ((G * b : ℕ) : ℝ) - lam⌉₊) ∧
      F.server i = au.chip ∧ au.audit.win .bandwidth = ⟨a, n⟩ ∧ F.cuts.τ j.castSucc = a ∧
      F.cuts.τ j.succ = a + n ∧ au.hbm.2 ∈ au.chip ∧
      (∀ y, hw.ends au.hbm.1 = (y, au.hbm.2) ∨ hw.ends au.hbm.1 = (au.hbm.2, y) → y ∉ au.chip) ∧
      (∀ ω, au.computation .bandwidth ω ∈ DeliveredWithin hw) ∧
      d.rate .oracle * (au.audit.win .bandwidth).len = q ∧ Nonempty (RealizesBandwidth G au.audit)

end Slowdown.Security

namespace Slowdown.Guarantees

open Verity ResourceAccounting Slowdown.Security

universe v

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

/-- **PoUB enforces the bits delivered, over a run.** PoUB's audit with a store of `N` blocks of `b` bits, `h`-bit
tags, `s` sampled blocks and at most `G` regenerations. At the verifier's output `a` the audit of window `(i, j)`
has the verdict `verdict a` and reads the amount `amount a`. Where the run is PoUB's audit of the machines at the
window on the hardware `hw` (`PoubAudited`), with `q` oracle queries, the audit enforces `DeliveredAtLeast` at the
amount the verifier reads, with error `((k − 1)/N)^s + s/2^h + C(q, k)/2^λ`, in the run. -/
def PoubDeliveredRun : Prop :=
  ∀ {L : Type*} {E α₀ : Type} [DecidableEq L] (N b h s G k lam : ℕ) [Nonempty (BandwidthCoins N b h s)]
    (I : Interaction.{_, v} α₀ (Computation L E)) (F : Frame L) (i : Fin F.n) (j : Fin F.cuts.J)
    (hw : Hardware L E) (verdict : α₀ → Prop) (amount : α₀ → ℕ) (q : ℕ), 0 < N →
    PoubAudited I F i j hw N b h s G k lam verdict amount q →
      (⟨verdict, fun a => DeliveredAtLeast F i j (amount a),
        ENNReal.ofReal ((((k - 1 : ℕ) : ℝ) / N) ^ s + (s : ℝ) / 2 ^ h + ((q.choose k : ℕ) : ℝ) / 2 ^ lam)⟩ :
        Narrowing α₀ (Computation L E)).Enforces I

end Slowdown.Guarantees
