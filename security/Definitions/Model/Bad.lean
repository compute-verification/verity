module

public import Definitions.Model.Computation
public import Definitions.Model.Training

/-!
# The prohibited computations (trusted)

`B F tb sh Y` is the computations that hold a reference training algorithm of more than `Y` counted multiplications
which meets the premises of the training bound `tb` (`Trains`) and shares at most `sh` with the declared circuit
(`Shared`). It reads the frame and nothing of the hardware.
-/

@[expose] public section

open InferenceOnly

namespace Slowdown.Security

open Verity ResourceAccounting Finset

variable {L E : Type*}

/-- **What a reference training algorithm shares with the declared circuit** in one window, at most: `o_s` bits
carried, `o_b` bits read and `o_w` counted multiplications. All three are zero when no gate is both the declared
circuit's and the algorithm's. -/
structure Shared where
  o_s : ℕ
  o_b : ℕ
  o_w : ℕ

section Trains

variable [DecidableEq L] (F : Frame L) (M : Computation L E)

/-- `Q` divides `c` by the frame's windows: its unit `(i, j)` is the gates `emb` sends into window `(i, j)`. -/
def Divides {c : RegisteredCircuit} (emb : Containment c.D (M.circuit F).D)
    (Q : Partition c.D (F.n * F.cuts.J)) : Prop :=
  ∀ i j g, g ∈ Q.gates (finProdFinEquiv (i, j)) ↔ emb.emb g ∈ M.window F i j

open Classical in
/-- **The reference training algorithm `c` trains inside `M`** at the training bound `tb`, sharing at most `sh` with
the declared circuit: `c`, threaded by `T`, is contained (`emb`) in what the developer's servers did, each thread `u`
started by the window `start u`, and

* `load`: each counted multiplication uses at least one unit of its location's compute;
* `prem`: the training bound's premises hold of `c` divided by the frame's windows, with the missed windows left out;
* `shared_carried`, `shared_read`, `shared_work`: of `c`'s novel gates, those outside its registered inputs, the
  declared circuit's gates hold at most `sh.o_s` bits carried into a covered window and `sh.o_b` bits it reads from
  outside its server, and at most `sh.o_w` of `c`'s counted multiplications in a missed window are the declared
  circuit's gates. -/
structure Trains (tb : Training) (sh : Shared) (c : RegisteredCircuit) (emb : Containment c.D (M.circuit F).D)
    (T : Threading c) (start : Fin T.m → Fin (F.n * F.cuts.J)) : Prop where
  load : ∀ g ∈ T.M, 1 ≤ M.usage.π (emb.emb g)
  prem : ∀ Q : Partition c.D (F.n * F.cuts.J), Divides F M emb Q → tb.Prem T Q F.missed start
  shared_carried : ∀ i j, finProdFinEquiv (i, j) ∉ F.missed →
    M.carries F i j (M.declared ∩ (c.θᶜ).map ⟨emb.emb, emb.emb_inj⟩) ≤ sh.o_s
  shared_read : ∀ i j, finProdFinEquiv (i, j) ∉ F.missed →
    M.reads F i j (M.declared ∩ (c.θᶜ).map ⟨emb.emb, emb.emb_inj⟩) ≤ sh.o_b
  shared_work : ∀ i j, finProdFinEquiv (i, j) ∈ F.missed →
    (T.M.filter fun g => emb.emb g ∈ M.window F i j ∩ M.declared).card ≤ sh.o_w

/-- **`ℬ`, the prohibited computations** at the training bound `tb`, the shared amounts `sh` and the count `Y`:
those in which some reference training algorithm trains (`Trains`) with more than `Y` counted multiplications. -/
def B (tb : Training) (sh : Shared) (Y : ℝ) : Set (Computation L E) :=
  {M | ∃ (c : RegisteredCircuit) (emb : Containment c.D (M.circuit F).D) (T : Threading c)
    (start : Fin T.m → Fin (F.n * F.cuts.J)), Trains F M tb sh c emb T start ∧ Y < T.M.card}

end Trains

end Slowdown.Security
