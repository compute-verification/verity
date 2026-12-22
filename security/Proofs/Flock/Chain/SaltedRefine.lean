import Proofs.Flock.Chain.RefineSound
import Proofs.Flock.Chain.SaltedCode
import Proofs.Flock.Soundness.Refine.Salted

/-!
# The code refines the salted table game, at Core's run

`code_refines` (`RefineSound.lean`) is at the unsalted game. This module is the same crossing for the game under a
leaf scheme, at the run of `RefineSession.lean`: the coins are `Live s`, the verdict is `accepts s prover first`, and
the strategy is the deployed simulation of the prover's play of the live table.

* `code_refinesL`: for any leaf scheme `Lf` and any verdict `pL` of a live outcome that an accepted run implies
  (`hver`), Core's run is accepted no more often than the salted game accepts against the simulated prover, given
  `Refine.Decodes` at the salted table's output. Nothing in it reads which leaf scheme `Lf` is.
* `verified_acceptsL`: the leaf-specific step at `hm96-sha512/v1`. When `Flock.verify` accepts a live outcome's proof
  files with a record that holds the outcome (`Verified`), for a well-formed statement with hm96 leaves, each rep's
  compiled game runs on its proof's messages and its stream's coins, and the salted game's verdict at `Refine.leaf512`
  holds on those runs, with the cap the prover's root concatenates and the openings and salts the proof files hold.
  With `TapesDecode` it is `Decodes` at `tableOutL H512 enc512 leaf512`.
-/

set_option autoImplicit false

namespace FlockChain

open Verity Verity.Game Verity.Flock.Argument FlockSoundness FlockSoundness.Refine FlockSoundness.Model
open _root_.Flock (Setup Stmt StreamRec Proof MerkleScheme decodeProof PT_LOCAL)
open FlockSoundness.Discharge.Exec (capOfRoot tableOutL)

local notation "𝔽" => FlockLevel3.GF128

/-! ## The refinement, for any leaf scheme -/

section Refinement

variable {K : Type} [Field K] [Fintype K] [DecidableEq K] {D Sl : Type} [Nonempty D] [Inhabited Sl]
variable {s : Setting} (dg : ByteArray → ByteArray) (w : Wire s.spec.mPts) (prover : Reply Ask)
  (first : Rounds.Message)

/-- **The code refines the table game under a leaf scheme**, at every prover and every first message of the verifier:
over the uniform live coins, Core's run is accepted no more often than the salted game accepts against the deployed
simulation of the prover's play, for a verdict `pL` every accepted run's outcome has and a decoder right on it. -/
theorem code_refinesL (A : Arith 𝔽 K) (H : List UInt8 → D) (E : Merkle.Enc (List 𝔽) D)
    (Lf : Merkle.Leaf (List 𝔽) Sl D H) (S : Model.Statement) (sch : Accounting.Schedule) (hm : 13 ≤ S.m)
    (ptLocal : ℕ) (pL : LiveOut s.spec.mPts → Prop) (opn : Array ByteArray → Opens 𝔽 D × Salts Sl)
    (dec : ℕ → ByteArray → List Game.Msg) (one : ℕ → Bool) (fin : Fin 2 → Array ByteArray → List Game.Msg)
    (capOf : ByteArray → Cap D)
    (hdec : Decodes (tableOutL H E Lf) pL (·.accepted = true) opn dec one fin capOf
      (fun pts (r : Fin 2) => repC (D := D) A r.val S sch hm (extraClaims S ptLocal s.spec.mPts pts)))
    (hver : ∀ ω, accepts s prover first ω → pL (Draws.out _ _ (draws dg prover s w first) ω)) :
    Claims.Pr (accepts s prover first) ≤
      expect (ind fun out : OutCL 𝔽 D Sl => out.accepted = true) (tableCL A H E Lf S sch hm ptLocal s.spec.mPts)
        ((simTable (tableOutL H E Lf) pL (·.accepted = true) opn dg dec one fin capOf (rounds s).length _
          (fun _ _ => allInh_repC A _ S sch hm _) hdec).strategy (strategy dg prover s w first) :
            Strategy (tableCL A H E Lf S sch hm ptLocal s.spec.mPts)) := by
  have hmono : Claims.Pr (accepts s prover first) ≤
      Claims.Pr fun ω => pL (Draws.out _ _ (draws dg prover s w first) ω) := Claims.Pr_mono hver
  rw [Draws.pr_out] at hmono
  have hle := live_le (tableOutL H E Lf) pL (·.accepted = true) opn dg dec one fin capOf (rounds s).length _
    (fun _ _ => allInh_repC A _ S sch hm _) hdec (strategy dg prover s w first)
  exact hmono.trans ((ENNReal.toReal_mono (ne_top_of_le_ne_top ENNReal.one_ne_top (prob_le_one _ _ _)) hle).trans
    (le_of_eq (prob_toReal _ (tableCL A H E Lf S sch hm ptLocal s.spec.mPts) _)))

end Refinement

/-! ## The code's verdict is the salted game's, at `hm96-sha512/v1` -/

/-- **A verified outcome is accepted by the salted game**, for a well-formed statement `t` with `hm96-sha512/v1`
leaves at its `fast100` schedule: both proof files decode, each rep's compiled game runs on its proof's messages and
its stream's coins, and the salted table's output on those runs is accepted. -/
theorem verified_acceptsL {s : Setting} {t : Stmt} {sch : Flock.Schedule} (wf : StmtWF t) (regions : RegionsWF t)
    (hmPts : s.spec.mPts = t.mPts) (hsch : Flock.fast100 t.m = some sch) (hm : 13 ≤ t.m)
    (hms : t.merkle = MerkleScheme.hm96Sha512) (o : LiveOut s.spec.mPts) (hv : Verified s t o) :
    ∃ (p₀ p₁ : Proof) (s₀ s₁ : StreamRec) (pend₀ pend₁ : PendL 𝔽 Dig),
      decodeProof (shapeOf (Setup.ofCircuit t) sch (2 * (stmtOf t wf (regionsOf t)).regions.length)) o.proofs[0]! =
        .ok p₀ ∧
      decodeProof (shapeOf (Setup.ofCircuit t) sch (2 * (stmtOf t wf (regionsOf t)).regions.length)) o.proofs[1]! =
        .ok p₁ ∧
      s₀.rounds.toList = pick (o.rep0, o.rep1) 0 ∧ s₁.rounds.toList = pick (o.rep0, o.rep1) 1 ∧
      Game.Plays fOf (repC execArith 0 (stmtOf t wf (regionsOf t)) (schedOf sch) hm
          (extraClaims (stmtOf t wf (regionsOf t)) PT_LOCAL s.spec.mPts o.pts))
        (repMsgs (Setup.ofCircuit t) sch (2 + 2 * (stmtOf t wf (regionsOf t)).regions.length) p₀ capDig)
        (s₀.rounds.toList.map (·.coins)) pend₀ ∧
      Game.Plays fOf (repC execArith 1 (stmtOf t wf (regionsOf t)) (schedOf sch) hm
          (extraClaims (stmtOf t wf (regionsOf t)) PT_LOCAL s.spec.mPts o.pts))
        (repMsgs (Setup.ofCircuit t) sch (2 + 2 * (stmtOf t wf (regionsOf t)).regions.length) p₁ capDig)
        (s₁.rounds.toList.map (·.coins)) pend₁ ∧
      (tableOutL H512 enc512 leaf512 (capOfRoot o.rootB) (pend₀, pend₁)
        (opensOf p₀ p₁ sch, saltsOf p₀ p₁ sch)).accepted = true := by
  obtain ⟨text, sess, hsess, ⟨hroot, hsize, hwidth, hpts, hstreams⟩, hver⟩ := id hv
  have hext : ∀ sess', Flock.Record.decode s.spec text = .ok sess' →
      ExtraRealizes (Setup.ofCircuit t) (stmtOf t wf (regionsOf t)) sess'.points
        (extraClaims (stmtOf t wf (regionsOf t)) PT_LOCAL s.spec.mPts (ptsOf s.spec.mPts sess'.points)) := by
    intro sess' h'
    obtain rfl := Except.ok.inj (hsess.symm.trans h')
    have := ofCircuit_extra t wf regions sess.points hsize (by rw [← hmPts]; exact hwidth)
    rw [← hmPts] at this
    exact this
  obtain ⟨sess', sch', p₀, p₁, s₀, s₁, pend₀, pend₁, hsess', hf, hp₀, hp₁, hs₀, hs₁, hpl₀, hpl₁, hv₀, hv₁, hok₀, hok₁⟩ :=
    verify_refines_hm96 s.spec (Setup.ofCircuit t) (stmtOf t wf (regionsOf t)) hm rfl rfl (ofCircuit_fold t wf _) hms
      _ text o.proofs hext hver
  obtain rfl := Except.ok.inj (hsess.symm.trans hsess')
  obtain rfl := Option.some.inj (hsch.symm.trans hf)
  obtain ⟨sess'', sch'', p₀', hsess'', hf'', hp₀', hcap⟩ := verify_cap s.spec (Setup.ofCircuit t)
    (stmtOf t wf (regionsOf t)) hm rfl rfl (ofCircuit_fold t wf _)
    (by rw [show (Setup.ofCircuit t).merkle = t.merkle from rfl, hms]; rfl) _ text o.proofs hext hver
  obtain rfl := Except.ok.inj (hsess.symm.trans hsess'')
  obtain rfl := Option.some.inj (hsch.symm.trans hf'')
  obtain rfl := Except.ok.inj (hp₀.symm.trans hp₀')
  rw [hpts, extraClaims_length] at hp₀ hp₁ hpl₀ hpl₁
  refine ⟨p₀, p₁, s₀, s₁, pend₀, pend₁, hp₀, hp₁, hstreams 0 s₀ hs₀, hstreams 1 s₁ hs₁, hpl₀, hpl₁, ?_⟩
  rw [← hroot, ← hcap]
  simp [tableOutL, hv₀, hv₁, hok₀, hok₁]

end FlockChain
