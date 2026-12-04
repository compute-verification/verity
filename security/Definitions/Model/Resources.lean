module

public import Definitions.Model.Hardware
public import Definitions.Model.Argument
public import Definitions.Model.Witness

/-!
# Resources: what the accounted part uses, and what a prohibited computation needs outside it (trusted)

A resource is something the hardware limits and a computation's gates use: work, bits held, bits delivered. In the
model it is a quantity (`Quantity`), a charge on each gate of a computation, and what a set of gates uses is its
gates' charges added (`Quantity.used`). A proof of resource use is about a part of the computation (`Part`), the
gates it accounts for: the declared circuit's gates (`Computation.declared`), or the registered inputs
(`Computation.registered`). Three sets of computations are stated in a quantity `q`, each at a number:

* `q.AtMost Y`: the whole computation uses at most `Y`. A limit of the hardware says it, or an attester's count.
* `q.AtLeast S X`: the gates of the part `S` use at least `X`. A proof of resource use establishes it: `q.audit S`
  is such a proof as a subprotocol, a verdict and an amount read off the verifier's output, and its security goal
  is that it enforces the set at the amount (`Narrowing.Enforces`): the verifier accepts while the part uses less
  than the amount with probability at most the error.
* `q.OutsideAtMost S Z`: the gates outside the part use at most `Z`.

`OutsideBounded`: a computation in the first two is in the third at `Z = Y − X`, for every quantity and part. The
bound is on what the gates outside the part use and not on what they compute: they read the part's gates. So what a
limit and an amount exclude is a property of the prohibited computations and the part together, `Needs`: every
prohibited computation uses, outside the part `S k`, more than `Z k` of some quantity `q k`. A computation whose
declared circuit computes what makes it prohibited uses nothing outside it, and no limit and amount exclude it.

The hardware's three resources are quantities, each at a location `X` and at ticks of its own:

* `Quantity.work X a b`: the work of the gates placed in `X` during `[a, b)`, each at its price;
* `Quantity.held X t`: the bits of `X`'s state at the tick `t`, what its leaves hold and what is in flight between
  them; and `Quantity.carried X t`, the bits of them that `X`'s gates read at `t` or later, which is what a
  computation after `t` has of what came before;
* `Quantity.delivered X a b`: the bits the links deliver to `X` during `[a, b)`, a bit counted at each tick it is
  read.

`Limits`: the hardware's clauses limit them, at the location's compute over the ticks, its memory, and its links'
capacity over the ticks. `Frame.work`, `Frame.held`, `Frame.carried` and `Frame.delivered` are they at a window of
the frame, and the amounts of `Definitions.Model.Amounts` are sets in them.

`Exhausted` is the security argument at these sets, for any resources and any prohibited computations. Each
resource `k` has a part `S k`, a limit `Y k` and an audit with a threshold `X k`, and the prohibited computations
are any set that needs more than `Y k − X k` outside the part (`Needs`), among the feasible computations in the
sets of the deployment's other subprotocols. The limit is the hardware's, or one the others' sets give, an
attester's count. Then the verifier accepts while the developer's computation is feasible and prohibited with
probability at most the errors added. Nothing is assumed of the prohibited computations but what they need.

The witnesses are at the run of `Definitions.Model.Witness`. With every gate the declared circuit's it is feasible
and the declared circuit uses all of the server's work, memory and link (`Exhausted_honest`); with none it is
feasible and uses the server's work outside the declared circuit (`Exhausted_nontrivial`).
-/

@[expose] public section

namespace Slowdown.Security

open Verity ResourceAccounting Finset

open scoped ENNReal

/-- **A quantity** of a computation: what each of its gates uses of one resource. -/
structure Quantity (L E : Type*) where
  charge : (M : Computation L E) → Fin M.run.A.N → ℕ

/-- **A part** of a computation: some of its gates, in every computation. The declared circuit's gates
(`Computation.declared`) are a part, and the registered inputs (`Computation.registered`). -/
abbrev Part (L E : Type*) := (M : Computation L E) → Finset (Fin M.run.A.N)

namespace Quantity

variable {L E : Type*} (q : Quantity L E)

/-- What the gates `G` of the computation `M` use: their charges added. -/
def used (M : Computation L E) (G : Finset (Fin M.run.A.N)) : ℕ := ∑ g ∈ G, q.charge M g

/-- **The computation uses at most `Y`.** -/
def AtMost (Y : ℕ) : Set (Computation L E) := {M | q.used M univ ≤ Y}

/-- **The part's gates use at least `X`.** -/
def AtLeast (S : Part L E) (X : ℕ) : Set (Computation L E) := {M | X ≤ q.used M (S M)}

/-- **The gates outside the part use at most `Z`.** -/
def OutsideAtMost (S : Part L E) (Z : ℕ) : Set (Computation L E) := {M | q.used M (S M)ᶜ ≤ Z}

/-- **A proof of use** of the quantity by the part `S`, as a subprotocol: at the verifier's output `a` its verdict
is `verdict a`, and it enforces that the part's gates use at least `amount a`, with error `δ`. -/
def audit (S : Part L E) {α : Type} (verdict : α → Prop) (amount : α → ℕ) (δ : ℝ≥0∞) :
    Narrowing α (Computation L E) :=
  ⟨verdict, fun a => q.AtLeast S (amount a), δ⟩

/-- **Work** at the location `X` over the ticks `[a, b)`: a computed gate placed in `X` during them uses its price
(`Usage.π`), and every other gate nothing. -/
noncomputable def work (X : Finset L) (a b : ℕ) : Quantity L E :=
  ⟨fun M g => if g ∈ M.run.A.region X (Set.Ico a b) then M.usage.π g else 0⟩

/-- **Bits held** at the location `X` at the tick `t`: a gate of `X`'s state there (`Actual.Run.state`) uses its
width, and every other gate nothing. A held bit counts whether or not a gate reads it again. -/
noncomputable def held (X : Finset L) (t : ℕ) : Quantity L E :=
  ⟨fun M g => if g ∈ M.run.state X t then M.run.A.w g else 0⟩

open Classical in
/-- **Bits carried** by the location `X` across the tick `t`: a gate placed in `X` that a gate placed in `X` at `t`
or later reads from before `t` uses its width, and every other gate nothing. A carried bit is a held bit that is
read again. -/
noncomputable def carried (X : Finset L) (t : ℕ) : Quantity L E :=
  ⟨fun M g => if g ∈ (M.run.A.into (M.run.A.region X (Set.Ici t))).filter fun a => M.run.A.x a ∈ X
    then M.run.A.w g else 0⟩

/-- **Bits delivered** to the location `X` over the ticks `[a, b)`: a gate placed outside `X` uses its width at each
tick of them at which a gate placed in `X` reads it. A bit read at two ticks is delivered twice. -/
noncomputable def delivered [DecidableEq L] (X : Finset L) (a b : ℕ) : Quantity L E :=
  ⟨fun M g => ∑ t ∈ Finset.Ico a b,
    if g ∈ (M.run.A.into (M.run.A.region X (Set.Ico t (t + 1)))).filter fun g => M.run.A.x g ∉ X then M.run.A.w g
    else 0⟩

end Quantity

namespace Frame

variable {L E : Type*} (F : Frame L) (i : Fin F.n) (j : Fin F.cuts.J)

/-- **Work at window `(i, j)`**: at server `i` over window `j`'s ticks. -/
noncomputable def work : Quantity L E := Quantity.work (F.server i) (F.cuts.τ j.castSucc) (F.cuts.τ j.succ)

/-- **Bits held at window `(i, j)`**: at server `i` at the cut that opens window `j`. -/
noncomputable def held : Quantity L E := Quantity.held (F.server i) (F.cuts.τ j.castSucc)

/-- **Bits carried into window `(i, j)`**: by server `i` across the cut that opens window `j`. -/
noncomputable def carried : Quantity L E := Quantity.carried (F.server i) (F.cuts.τ j.castSucc)

/-- **Bits delivered at window `(i, j)`**: to server `i` over window `j`'s ticks. -/
noncomputable def delivered [DecidableEq L] : Quantity L E :=
  Quantity.delivered (F.server i) (F.cuts.τ j.castSucc) (F.cuts.τ j.succ)

end Frame

/-- **What the prohibited computations need outside the accounted parts.** Among the computations `D`, every
computation of `B` uses, outside the part `S k`, more than `Z k` of some quantity `q k`. It is a property of `B`
and the parts together, since the gates outside a part read its gates. -/
def Needs {L E : Type*} {ι : Type*} (q : ι → Quantity L E) (S : ι → Part L E) (Z : ι → ℕ)
    (D B : Set (Computation L E)) : Prop :=
  ∀ M ∈ D ∩ B, ∃ k, M ∉ (q k).OutsideAtMost (S k) (Z k)

end Slowdown.Security

namespace Slowdown.Guarantees

open Verity ResourceAccounting Slowdown.Security Slowdown.Security.Witness

open scoped ENNReal

universe v

/-- **A limit and a proof of use bound what the gates outside the accounted part use.** A computation that uses at
most `Y` of a quantity, and the gates of whose part `S` use at least `X` of it, uses at most `Y − X` of it outside
the part. -/
def OutsideBounded : Prop :=
  ∀ {L E : Type*} (q : Quantity L E) (S : Part L E) (Y X : ℕ),
    q.AtMost Y ∩ q.AtLeast S X ⊆ q.OutsideAtMost S (Y - X)

/-- **The hardware limits its three resources.** On the hardware `hw`, at a location `X` and ticks `[a, b)`: a
computation within the compute rate does at most `hw.compute X * (b - a)` work in `X` over the ticks, and one
within memory holds at most `hw.M X` bits in `X` at the tick `a`, where `X` is a location the limits are stated at;
and to a computation within the links they deliver at most `linkCapacity hw.ends hw.β X * (b - a)` bits over the
ticks. -/
def Limits : Prop :=
  ∀ {L E : Type*} [DecidableEq L] [Fintype E] (hw : Hardware L E) (X : Finset L) (a b : ℕ),
    (X ∈ hw.units → WorkWithin hw ⊆ (Quantity.work X a b).AtMost (hw.compute X * (b - a))) ∧
    (X ∈ hw.units → HeldWithin hw ⊆ (Quantity.held X a).AtMost (hw.M X)) ∧
    DeliveredWithin hw ⊆ (Quantity.delivered X a b).AtMost (linkCapacity hw.ends hw.β X * (b - a))

/-- **An accepted run leaves no prohibited computation the resources it needs, outside the errors added.** `I` is
the run, `H` the feasible computations and `B a` the prohibited ones at the output `a`. `others` are the
subprotocols the deployment runs beside the audits. Each resource `k` is a quantity `q k` with a part `S k`: every
feasible computation in the others' sets uses at most `Y k` of it, and an audit enforces, with error `δ k`, that the
part uses at least the amount `amount k a` it reads off the output, which the verifier compares with the threshold
`X k`. Where the prohibited computations need more than `Y k - X k` outside the parts (`Needs`), among the feasible
computations in the others' sets, for every program the verifier accepts while the program's computation is feasible
and prohibited with probability at most the errors added. -/
def Exhausted : Prop :=
  ∀ {L E : Type*} {α ι : Type} [Fintype ι] (I : Interaction.{_, v} α (Computation L E))
    (others : List (Narrowing α (Computation L E))) (q : ι → Quantity L E) (S : ι → Part L E)
    (verdict : ι → α → Prop) (amount : ι → α → ℕ) (δ : ι → ℝ≥0∞) (Y X : ι → ℕ) (H : Set (Computation L E))
    (B : α → Set (Computation L E)),
    (∀ a k, H ∩ (Narrowing.all others).enforced a ⊆ (q k).AtMost (Y k)) →
    (∀ p ∈ others, p.Enforces I) →
    (∀ k, ((q k).audit (S k) (verdict k) (amount k) (δ k)).Enforces I) →
    (∀ a, Needs q S (fun k => Y k - X k) (H ∩ (Narrowing.all others).enforced a) (B a)) →
    ∀ P, Sound (I.run P) (fun a => (∀ p ∈ others, p.verdict a) ∧ ∀ k, verdict k a ∧ X k ≤ amount k a)
      (fun a => I.circuit P a ∈ H → I.circuit P a ∉ B a) ((others.map (·.error)).sum + ∑ k, δ k)

/-- **`Exhausted`'s premises hold together** at the run with every gate the declared circuit's, on the hardware of
one unit of work a tick, one bit of memory and one bit a tick of link: the computation is feasible, and over the
one tick the declared circuit does the server's one unit of work, holds its one bit and is delivered its link's
one, each resource at its limit. -/
def Exhausted_honest : Prop :=
  served ∈ H (hw 1 1 1) ∧ served ∈ (Quantity.work {true} 0 1).AtLeast Computation.declared 1 ∧
    served ∈ (Quantity.held {true} 0).AtLeast Computation.declared 1 ∧
    served ∈ (Quantity.delivered {true} 0 1).AtLeast Computation.declared 1

/-- **`Exhausted` without the audit**: the run with no gate the declared circuit's is feasible on the same hardware,
its declared circuit does no work, and outside the declared circuit it does the server's one unit of work, more
than a limit of one leaves beside a threshold of one. -/
def Exhausted_nontrivial : Prop :=
  trained ∈ H (hw 1 1 1) ∧ trained ∉ (Quantity.work {true} 0 1).AtLeast Computation.declared 1 ∧
    trained ∉ (Quantity.work {true} 0 1).OutsideAtMost Computation.declared (1 - 1)

end Slowdown.Guarantees
