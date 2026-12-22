module

public import Proofs.Flock.Soundness.ZK.SHVZK

/-!
# One masked Flock repetition is SHVZK: the deployed table's repetition

The deployed model of a masked Flock table at a fixed coin vector (`FlockSoundness.ZK.Table`) holds two repetitions.
Repetition `r`'s part of the view (`repOf`) is what VEIL adds to Flock: the masked values `v + h` (`masked`), the
inner proof's messages (`(ρ_in, σ_in)`, `Y₁ = h + β·μ`, `Y₂ = pad_h + β·pad_μ`, `τ` with its salt and commitment) and
the pads tree's opened columns `C_h`, `C_μ` with their salts and leaves.

* `ZkParams`: the table's parameter conditions, stated once: the rank check, both codes' padding onto the opened
  positions, each `W^r` bijective, and `β^r ≠ 0` (the coins where the prover refuses nothing).
* `rep_shvzk`: at those coins, repetition `r`'s view under the reference prover and under `S_shvzk` on any dummy witness
  have the same distribution.
* `masked_hides`: the masked values alone, VEIL's `hmsgs` for Flock: their law is the simulator's fresh values, which
  read no witness.
-/

@[expose] public section

namespace FlockArgument.Masked

open FlockSoundness.ZK FlockSoundness.ZK.Table

variable {F K W Salt Seed D Hi VL : Type} [Field F] [Field K] (T : Table F K W Salt Seed D Hi VL)

/-- Repetition `r`'s part of the view: its masked values, its inner proof's messages with `τ`'s salt and commitment,
and its pads tree's opened columns with their salts and leaves. -/
abbrev RepView := (Fin T.nE → F) × (F × F) × (PadIdx T.nE → F) × (Fin T.nPad → F) × F × Salt × D
  × (Fin T.nQ → F) × (Fin T.nQ → F) × (Fin T.nQ → Salt) × ((Fin T.nQ → D) × (Fin T.nPU → D))

/-- Repetition `r`'s part of a view. -/
def repOf (r : Fin 2) (v : T.View) : RepView T :=
  (v.masked r, v.inner r, v.Y1 r, v.Y2 r, v.tau r, v.ytau r, v.tauCom r, v.ch r, v.cm r, v.saltsP r, v.leavesP r)

variable [CharP F 2]

/-- **The table's parameter conditions** at its coin vector: the coins where the honest prover refuses nothing, with T4
for both codes at their opened positions. -/
structure ZkParams : Prop where
  rank : T.Rank
  padOnto : T.PadOnto
  wr : ∀ r, Function.Bijective fun p : F × F => T.Wr r p.1 p.2
  padsOnto : T.PadsOnto
  beta : ∀ r, T.β r ≠ 0

variable [AddCommGroup Salt] [AddCommGroup Seed] [AddCommGroup Hi]
  [Fintype F] [DecidableEq F] [Fintype K] [DecidableEq K] [Fintype Salt] [DecidableEq Salt] [Fintype Seed]
  [DecidableEq Seed] [Fintype Hi] [DecidableEq Hi]

/-- **One masked Flock repetition is SHVZK** at every coin vector where the prover refuses nothing: on a witness whose
region claims send the public values and whose pads satisfy the inner proof's constraint, repetition `r`'s view and the
simulator's (`S_shvzk` on any dummy witness `w₀`, fixed before the witness) have the same distribution. -/
theorem rep_shvzk (hP : ZkParams T) (w : W) (hreg : T.sReg w = T.pubReg) (hinner : T.InnerHolds w) (w0 : W)
    (r : Fin 2) : SameDist (fun ω => repOf T r (T.view w ω)) (fun σ => repOf T r (T.sim w0 σ)) :=
  (T.table_shvzk hP.rank hP.padOnto hP.wr hP.padsOnto hP.beta w hreg hinner w0).comp (repOf T r)

/-- **VEIL's `hmsgs` for Flock**: the masked values' law is the simulator's, whose masked values are fresh draws
(`sim`'s `σ.2.2.1.2`) and read no witness. -/
theorem masked_hides (hP : ZkParams T) (w : W) (hreg : T.sReg w = T.pubReg) (hinner : T.InnerHolds w) (w0 : W)
    (r : Fin 2) : SameDist (fun ω => (T.view w ω).masked r) (fun σ : T.SimRand => (σ.2.2.1.2 r).1) :=
  (rep_shvzk T hP w hreg hinner w0 r).comp Prod.fst

end FlockArgument.Masked
