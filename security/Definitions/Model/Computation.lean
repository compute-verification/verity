module

public import Definitions.Registration.Physical
public import Definitions.InferenceOnly

/-!
# A computation, and the frame it is measured at (trusted)

* **A computation** (`Computation`): everything the machines did, as a run (`ResourceAccounting.Actual.Run`: the
  actual circuit, its gates' values and what each leaf holds at each tick) with what each gate uses of its location's
  compute and the link each wire runs on, the registered inputs, and the gates of the declared circuit (`declared`),
  which the amounts are about.
* **The frame** (`Frame`), public: the developer's servers, the run's ticks cut into windows (one server, one
  interval between two cuts), and the windows the memory and bandwidth audits don't cover (`missed`). It holds no
  hardware.
* **What a computation does in a window** (`Computation.holds`, `carries`, `reads`, `delivered`, and the work of
  `Computation.window`'s gates): the quantities the amounts, the hardware's limits and a reference training
  algorithm's needs are each stated in.
-/

@[expose] public section

open InferenceOnly

namespace Slowdown.Security

open Verity ResourceAccounting Finset

/-- **The frame**, public: the developer's `n` pairwise disjoint servers, the ticks `[0, t)` cut into windows, and
the windows `missed` that the memory and bandwidth audits don't cover. Window `(i, j)` is the server `i` over the
ticks between cuts `j` and `j + 1`. -/
structure Frame (L : Type*) where
  n : ℕ
  server : Fin n → Finset L
  disjoint : ∀ i j, i ≠ j → Disjoint (server i) (server j)
  t : ℕ
  cuts : Cuts t
  missed : Finset (Fin (n * cuts.J))

namespace Frame

/-- **The frame of one server** `X`. -/
abbrev single {L : Type*} (X : Finset L) (t : ℕ) (cuts : Cuts t) (missed : Finset (Fin (1 * cuts.J))) : Frame L where
  n := 1
  server _ := X
  disjoint i j h := absurd (Subsingleton.elim i j) h
  t := t
  cuts := cuts
  missed := missed

variable {L : Type*} (F : Frame L)

/-- The ticks of window `j`: `[τ j, τ (j + 1))`. -/
def span (j : Fin F.cuts.J) : Set ℕ := Set.Ico (F.cuts.τ j.castSucc) (F.cuts.τ j.succ)

/-- The length of window `j`, in ticks. -/
def len (j : Fin F.cuts.J) : ℕ := F.cuts.τ j.succ - F.cuts.τ j.castSucc

/-- `ω`: the longest window, in ticks. -/
def ω : ℕ := univ.sup F.len

end Frame

/-- **A computation**: the run of everything the machines did (its actual circuit `run.A`, its gates' values and what
each leaf holds at each tick), what each of its gates uses of its location's compute and the link each wire runs on
(`usage`), the input gates registered before the run, and the gates of the declared circuit. -/
structure Computation (L E : Type*) where
  run : Actual.Run L
  usage : Usage run.A E
  registered : Finset (Fin run.A.N)
  registered_input : ∀ a ∈ registered, run.A.isInput a = true
  declared : Finset (Fin run.A.N)

namespace Computation

variable {L E : Type*} [DecidableEq L] (M : Computation L E) (F : Frame L)

/-- The gates of window `(i, j)`: the computed gates placed on server `i` during window `j`'s ticks. -/
noncomputable def window (i : Fin F.n) (j : Fin F.cuts.J) : Finset (Fin M.run.A.N) :=
  M.run.A.region (F.server i) (F.span j)

/-- The bits of `G` server `i` holds at the cut that opens window `j`: the part in `G` of its state there, what its
leaves hold and what is in flight between them (`Actual.Run.state`). A held bit counts whether or not a gate reads it
again. -/
noncomputable def holds (i : Fin F.n) (j : Fin F.cuts.J) (G : Finset (Fin M.run.A.N)) : ℕ :=
  M.run.A.width (M.run.state (F.server i) (F.cuts.τ j.castSucc) ∩ G)

/-- The bits of `G` server `i` carries across the cut that opens window `j`: those of its state there that its gates
read at the cut or later. -/
noncomputable def carries (i : Fin F.n) (j : Fin F.cuts.J) (G : Finset (Fin M.run.A.N)) : ℕ :=
  M.run.A.stateIn (F.server i) (F.cuts.τ j.castSucc) G

/-- The bits of `G` window `(i, j)` reads from outside its server. -/
noncomputable def reads (i : Fin F.n) (j : Fin F.cuts.J) (G : Finset (Fin M.run.A.N)) : ℕ :=
  M.run.A.width (((M.run.A.into (M.window F i j)).filter fun g => M.run.A.x g ∉ F.server i) ∩ G)

/-- The bits of `G` the links deliver to server `i` during window `j`: at each of the window's ticks, the bits of `G`
the server's gates placed at that tick read from outside it. A bit read at two ticks is delivered twice. -/
noncomputable def delivered (i : Fin F.n) (j : Fin F.cuts.J) (G : Finset (Fin M.run.A.N)) : ℕ :=
  ∑ t ∈ Finset.Ico (F.cuts.τ j.castSucc) (F.cuts.τ j.succ),
    M.run.A.width (((M.run.A.into (M.run.A.region (F.server i) (Set.Ico t (t + 1)))).filter
      fun g => M.run.A.x g ∉ F.server i) ∩ G)

/-- What the developer's servers did over `[0, t)`, as a circuit whose inputs are what it reads, with the registered
inputs its baseline (`Placed.declaration`). -/
noncomputable def circuit : RegisteredCircuit :=
  M.run.A.declaration (univ.biUnion F.server) F.t M.registered M.registered_input

end Computation

end Slowdown.Security
