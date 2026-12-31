module

public import Proofs.Constructions.FlockTyped.DeployedMaskedOpeningContract
public import Proofs.Constructions.FlockTyped.DeployedSessionConverse
public import Proofs.Constructions.FlockTyped.DeployedHiddenOpening
public import Proofs.Flock.Soundness.Discharge.ZkExec.RunsSeams

/-! **The masked opening's contract**: an accepting run of `Flock.Zk.ligerito` is the typed check (`opening_run`, from
`hidden_run`), and the typed check makes it run (`opening_runs`, from `hidden_runs`), at the ring switch's basis. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Constructions.FlockTyped FlockSoundness FlockSoundness.Refine Verity
open _root_.Flock (F128 F256 Round Transcript)
open _root_.Flock.RecAlgebra (RunsT)

/-- The masked opening's level 0 lane coins, from round k. -/
def hiddenLanes (m : ℕ) (rs : Array Round) (k : ℕ) : List (Wide F128) := widesFrom rs (k + 2) (firstLanes m)

/-- An accepting run of the deployed masked opening gives the typed check's clear part and its rows. -/
theorem opening_run (S : Constraints) : OpeningRun S := by
  intro sch tPad T cap p z r cs b rs P rec t' hs hr wf seven total basis run
  obtain ⟨low, high, -⟩ := Discharge.ZkExec.zk_schedule_seams _ _ _ _ hs
  obtain ⟨total', basis'⟩ := b
  subst total basis
  obtain ⟨shape, hold, bit, -, ⟨lg, eq, rows⟩, rounds, k⟩ := hidden_run S low high sch tPad hs (claimsOf cs) cs
    (claimsOf_isClaim cs) rs (switchStart S) (fun k => seven k.val k.isLt) T cap p z r wf run
  exact ⟨shape, hold, bit, fun lg' eq' => Except.ok.inj (eq.symm.trans eq') ▸ rows, rounds, k⟩

theorem hiddenLanes_dims (m : ℕ) (low : 22 ≤ m) (high : m ≤ 35) (rs : Array Round) (k : ℕ) :
    (origT (hiddenLanes m rs k) (Converse.lanesAfter m rs (k + 2))).length + lastCols m = m - 7 := by
  have four : ∀ x ∈ Converse.lanesAfter m rs (k + 2), x.length = 4 := by
    intro x hx
    simp only [Converse.lanesAfter, List.mem_map, List.mem_range] at hx
    obtain ⟨j, _, rfl⟩ := hx
    rw [Converse.lanesOf_length, Converse.levelAt_lanes _ _ (by omega)]
  unfold origT
  rw [Converse.tails_length _ four, show (hiddenLanes m rs k).length = firstLanes m by simp [hiddenLanes, widesFrom],
    show (Converse.lanesAfter m rs (k + 2)).length = levelsAt m - 1 by simp [Converse.lanesAfter]]
  exact dims_sum m low high

/-- The typed masked opening's check makes the deployed one run, over a coin array. -/
theorem opening_runs (S : Constraints) : OpeningRuns S := by
  intro sch tPad T cap p z r cs b κ hs hr seven total basis answered shape v hold bit
  obtain ⟨low, high, -⟩ := Discharge.ZkExec.zk_schedule_seams _ _ _ _ hs
  have seven' : ∀ k : Fin S.claims, ((Converse.roundsOf κ)[switchStart S + k.val]!).coins.size = 7 := fun k => by
    have e := Converse.coinsAt_roundsOf κ (switchStart S + k.val)
    unfold coinsAt at e
    rw [e]; exact seven k.val k.isLt
  obtain ⟨width, entries⟩ := basis_residual S (claimsOf cs) cs (claimsOf_isClaim cs) (Converse.roundsOf κ)
    (switchStart S) seven' _ _ (lastCols S.m)
    (hiddenLanes_dims S.m (by omega) high (Converse.roundsOf κ) (openingStart S))
  have table : basisTable S cs (Converse.roundsOf κ) (switchStart S) =
      fun y => if h : y < 2 ^ (S.m - 7) then b.basis[y] else 0 := by rw [basis]; rfl
  rw [table] at entries
  obtain ⟨runs, lg, eq, rows⟩ := hidden_runs S low high sch tPad hs cap p z r hr _ T b total κ (openingStart S) answered
    shape width entries hold bit
  exact ⟨_, lg, runs, eq, rows⟩

end Constructions.FlockTyped.Deployed
