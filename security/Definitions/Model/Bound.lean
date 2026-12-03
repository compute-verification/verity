module

public import Definitions.Model.Hardware
public import Definitions.Model.Bad

/-!
# The bound on training (trusted)

The calculator: from a hardware, a training bound, the amounts and what a reference training algorithm shares with
the declared circuit, the most counted multiplications of a reference training algorithm a computation can hold
(`Frame.bound`). What is unaccounted for is a limit of the hardware less the amount accounted for of it, with what
is shared. A window the memory and bandwidth audits cover reads at most the unaccounted bits (`Frame.unaccounted`),
and holds the training bound's count at that; a window they miss holds at most the unaccounted work
(`Frame.unaccountedWork`), a counted multiplication being a unit of work whatever the algorithm. A subprotocol a
deployment does not run leaves its amount at zero, and a deployment with no memory or bandwidth audit misses every
window.

`Slowdown.Guarantees.Secure` is that this bound is one: no feasible computation consistent with the amounts holds
more.
-/

@[expose] public section

open InferenceOnly

namespace Slowdown.Security

open Verity ResourceAccounting Finset

variable {L E : Type*}

namespace Frame

section Work

variable (F : Frame L) (hw : Hardware L E)

/-- **The counted multiplications of a reference training algorithm the windows `I` can hold** on the hardware
`hw`, where work is what is accounted for: in each, the work its server's limit leaves over the window's ticks beside
the `x_w i j` accounted for at that server and window, with the multiplications shared with the declared circuit. A
window with no verdict has the amount zero. -/
def unaccountedWork (I : Finset (Fin (F.n * F.cuts.J))) (x_w : Fin F.n → Fin F.cuts.J → ℕ) (sh : Shared) : ℕ :=
  ∑ u ∈ I, (F.Φ hw * F.len (finProdFinEquiv.symm u).2 - x_w (finProdFinEquiv.symm u).1 (finProdFinEquiv.symm u).2 +
    sh.o_w)

end Work

variable [Fintype E] (F : Frame L) (hw : Hardware L E)

/-- **The bits of a reference training algorithm a covered window can read** on the hardware `hw`: what the memory
limit leaves beside the `x_s` bits accounted for, what the smaller of the links' capacity and the `y_b` bits that
entered leaves beside the `x_b` bits accounted for, and what the algorithm shares with the declared circuit. -/
noncomputable def unaccounted (x_s x_b y_b : ℕ) (sh : Shared) : ℕ :=
  (F.m hw - x_s + sh.o_s) + (min (F.b hw * F.ω) y_b - x_b + sh.o_b)

/-- **The bound on training** on the hardware `hw`: the counted multiplications a computation can hold of a reference
training algorithm. The covered windows hold at most the training bound's count at `S' = unaccounted` bits read a window
(`tb.bound`), and the missed windows the unaccounted work. -/
noncomputable def bound (x_s x_b x_w y_b : ℕ) (tb : Training) (sh : Shared) : ℝ :=
  tb.bound (F.n * F.cuts.J - F.missed.card) (F.unaccounted hw x_s x_b y_b sh : ℕ) +
    (F.unaccountedWork hw F.missed (fun _ _ => x_w) sh : ℕ)

/-- **The bound on training is defined and at most `Y`**: where the memory and bandwidth audits cover a window, the
training bound is defined at what a covered window can read (`tb.Valid`); and the bound is at most `Y`. Where they
miss every window the bound is the missed windows' sum alone, and nothing is asked of the training bound. -/
def BoundAtMost (x_s x_b x_w y_b : ℕ) (tb : Training) (sh : Shared) (Y : ℝ) : Prop :=
  (F.missed ≠ univ → tb.Valid (F.unaccounted hw x_s x_b y_b sh : ℕ)) ∧ F.bound hw x_s x_b x_w y_b tb sh ≤ Y

end Frame

end Slowdown.Security
