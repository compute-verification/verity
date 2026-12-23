import Proofs.Constructions.Core
import Proofs.Constructions.Pouw.Extract
import security.Proofs.Accounting.Compute.Sampling

/-!
# PoUW, the adapter: what Core's `accounting` still asks of Pearl+

The only file here that mentions Core. Core's compute accounting (`Verity.Compute.accounting`) prices the circuit the
prover's machine ran, `C`, given the declared bits. For Pearl+ the declared bits are the committed ticket words'
(`declaredBit`). Two of its premises have nothing behind them, `CorePouw` and `CoreFull`; `core_accounting` is the
caller that needs them. `published_good` speaks of the committed words only: it never mentions a machine, a circuit it
ran, or a time.
-/

namespace Verity.Constructions.Pouw

open Security Verity.Compute Verity.PoUW

/-- A bit of the run's ticket words: call, row, column, bit. -/
abbrev Bit : Type := ℕ × ℕ × ℕ × ℕ

/-- The declared value of a bit: the committed word's. -/
def declaredBit (τ : _root_.Pouw.PearlC.Trace) : Bit → Bool := fun (u, i, j, n) =>
  match τ u with
  | some c => (c.ticket i j).testBit n
  | none => false

variable {W Seed Block : Type}

/-- **Open: correspondence.** On every run in the family `E`, the declared bits of the good tiles are the values `z` the
machine computed. What is missing: good tiles (`published_good`) only say each committed word equals the salted product.
Nothing shows that the machine priced, rather than a helper, computed that word, by the deadline, at a position fixed
across `E`. It is false of an arbitrary `z`, so it has to be proved for the machine's own. -/
def CorePouw (E : W → Prop) (b : Batch Bit Block) (M : Block → Bool) (one workError : Seed → Prop)
    (τ : Seed → W → _root_.Pouw.PearlC.Trace) (z : Seed → W → Bit → Bool) : Prop :=
  ∀ w, one w → ¬ workError w → ∀ i ∈ credited b.positions b.needs M, ∀ a, E a → declaredBit (τ w a) i = z w a i

variable {Op : ℕ → Type}

/-- **Open: joint cost.** Given its inputs and all the ticket bits `z`, the whole trace of the machine's circuit is rebuilt
throughout `E` with at most `c` gates. What is missing: an upper bound on everything the machine did besides the
tickets. `CostAssumption` can't give it: it bounds below what the tickets cost. -/
def CoreFull (C : Seed → CircuitDescription Op) (eval : ∀ {n}, Op n → Bits n → Bool) (E : W → Prop)
    (x : ∀ w, W → (C w).Trace) (b : Batch Bit Block) (one workError : Seed → Prop) (z : Seed → W → Bit → Bool)
    (c : ℕ) : Prop :=
  ∀ w, one w → ¬ workError w → (given (C w) (x w) (z w) b.positions) ⟶[eval, E, c] (x w)

/-- Core's compute accounting for Pearl+'s ticket bits, from the two open premises, SPOT's bound and a valid trace. -/
theorem core_accounting (pairs : List Seed) (b : Batch Bit Block) (t : Target) (M : Block → Bool)
    (one spotError workError : Seed → Prop)
    (spot : ¬ b.harmful t M ∨ hits pairs one ≤ t.error.allowance pairs.length + hits pairs spotError)
    (C : Seed → CircuitDescription Op) (eval : ∀ {n}, Op n → Bits n → Bool) (E : W → Prop) (x : ∀ w, W → (C w).Trace)
    (τ : Seed → W → _root_.Pouw.PearlC.Trace) (z : Seed → W → Bit → Bool) (c : ℕ)
    (valid : ∀ w a, E a → ∀ g, (C w).correctAt eval (x w a) g) (full : CoreFull C eval E x b one workError z c)
    (pouw : CorePouw E b M one workError τ z) :
    hits pairs (fun w => one w ∧
      ¬ ((given (C w) (x w) (fun a => declaredBit (τ w a)) (credited b.positions b.needs M))
        ⟶[eval, E, c + (b.positions.length - t.minSurvivors)] (x w))) ≤
      t.error.allowance pairs.length + hits pairs spotError + hits pairs workError :=
  accounting pairs b t M one spotError workError spot C eval E x z (fun w a => declaredBit (τ w a)) valid full pouw

/-! ## The check in Core's period -/

open PouwVerifier.PearlPlus _root_.Pouw.PearlPlus _root_.Pouw.PearlPlus.Bridge _root_.Pouw.PearlPlus.Sample
  Properties.Pouw.PearlPlus in
/-- **An accepted run of Core's period holds a PoUW run the deployed check accepts** (`Core.AcceptedRun.report`): of the input
and the openings its report reads as, `opened_good` holds. The input carries the coins it was sampled by; that they came after
the commitments is not in this statement (`Rounds.pouw` orders them). -/
theorem sound_of_run {Q R Coins : Type} {I : Rounds.Inputs} {X Stated : Type} {p v sender : Rounds.Party}
    {policy : Rounds.Message → Bool} {accounting : List (Rounds.Graph I 1)} {input : I sender X}
    {observe : X → Rounds.Message} {select : Rounds.Message → Option Stated}
    {read : Rounds.Message → Option (Input × (ℕ → ℕ → Except String TileOpening))}
    (run : Core.AcceptedRun I p v policy accounting)
    (mem : Rounds.network sender v input observe select
      (fun _ r => (read r).any fun x => (check x.1 x.2).accept) ∈ accounting) :
    ∃ m i r x pl, run.SentBy sender m i r ∧ read r = some x ∧ plan x.1 = .ok pl ∧
      (x.1.testInstance = false → OneOperand pl.passes → ∀ (H : Q → R) (s : Coins),
        ∀ c ∈ _root_.Pouw.PearlPlus.Sample.cells pl.passes, c.weight.1 ∈ pl.todo →
          tileCells c ≠ 0 →
          GoodCell (fun _ : Coins => runSalt pl.passes) (runRoot pl.passes) H s pl.passes
              (workloadOf pl.passes (· ∈ pl.todo) x.2) (traceOf pl.passes (· ∈ pl.todo) x.2) c ∨
            (∃ o why, x.2 c.i c.weight.1.2 = .ok o ∧
              checkTile c.p (noiseOf c.p c.weight.1.2) c.weight.1.2 o = .overInertBound why) ∨
            SelfBreak pl x.2) := by
  obtain ⟨m, d, _, i, r, x, -, -, hr, hx, ok⟩ := run.report mem
  obtain ⟨pl, hpl, -⟩ := accept_checks _ _ ok
  exact ⟨m, i, r, x, pl, hr, hx, hpl, fun ht hone H s _ hc hdo hw => opened_good H s ok hpl ht hone hc hdo hw⟩

end Verity.Constructions.Pouw
