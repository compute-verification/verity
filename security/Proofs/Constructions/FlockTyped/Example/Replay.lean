module

public import Proofs.Constructions.FlockTyped.Example.MaskedRun
public import Proofs.Constructions.FlockTyped.ProjectedSession
public import Proofs.Constructions.FlockTyped.MaskedBitHonest

/-! Compare the messages in the two native tests with actual bit delivery.
The test harness has the whole challenge tape. The live prover sees only
the challenges sent so far. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Example
open Verity Verity.Security Rounds Rounds.Execution Deployed
open _root_.Flock (F128)

theorem openingCoins_fit (S : Constraints) (levels : List Level) (tag : Nat) :
    (openingCoins S tag levels).FitAt levels S := by
  refine ⟨by simp [openingCoins, coins], by simp [openingCoins], fun l h => ?_,
    by simp [openingCoins, wideCoins], by simp [openingCoins, queryCoins, coins]⟩
  simp [openingCoins, wideCoins, queryCoins, coins]

theorem sessionCoins_fit (S : Constraints) : (sessionCoins S).Fit :=
  ⟨openingCoins_fit S (schedule S.m) 1100, openingCoins_fit S (schedule S.m) 2100⟩

theorem maskedSessionCoins_fit (S : Constraints) : (maskedSessionCoins S).Fit := by
  have fit (tag : Nat) : (maskedCoins S tag).Fit :=
    ⟨openingCoins_fit S (hiddenSchedule S.m) (tag + 100),
      by simp [maskedCoins,coins], by simp [maskedCoins,coins]⟩
  exact ⟨fit 1000,fit 2000⟩

variable (least limit : Nat)
local notation "shape" => constraints toy statement least
local notation "slot" => maskSlot toy statement
local notation "table" => readBlock (shape) (block toy statement opening)
local notation "setup" => (constraints toy · least)

private theorem table_eq : table = encode toy statement least opening := rfl

/-- The compiled messages in `run` give exactly the live verdict at
every limit that fits the frames. -/
theorem replay_honest :
    let c := sessionCoins (shape)
    let t := tape (schedule (shape).m) 1536
    let m := IOP.compile sizedNode sizedLeaf 1536 low t c
      (IOP.prove lagrange skip pinned packing omega low (shape) table c)
    let ms := (Format.session numberCodec 128 digestCodec 512 (shape)).write m
    (∀ v ∈ ms, v.length ≤ limit) →
      (Endpoint.runAgainst verifier prover (projectedVerifier (shape) limit c)
        (compiledProver toy statement least opening t)).any Prod.fst =
      verifyPlain setup statement nativePath (challengeTape (shape) c) ms := by
  intro c t m ms fits
  have long : tapeBits 1536 (shape) ≤ t.length := by
    simp only [t,tape,List.length_map,List.length_range,tapeBits]
    omega
  have delivered : projectedReplies (shape) limit (compiledProver toy statement least opening t) c = some ms := by
    refine (projected_transcript_iff toy statement least limit opening t c (sessionCoins_fit _) ms).mpr
      ⟨long,?_,fits⟩
    unfold ms m
    rw [table_eq, IOP.compile_prove (constraints := setup) (tableOf := (encode toy · least))]
  rw [projectedVerifier_native setup statement limit _ c (sessionCoins_fit _),delivered,Option.any_some]

/-- Whenever the masked fixture produces messages, the live prover
delivers the same frames. The fixture does not model a stopped prefix. -/
theorem masked_replay_honest :
    let c := maskedSessionCoins (shape)
    let r := maskedTape (shape) slot 1536
    let t := window r
    ∀ tables, IOP.proveMasked low lagrange skip pinned packing omega _root_.Flock.Zk.PAD_C
      (shape) slot table t c = some tables →
    let m := IOP.compileMasked sizedNode sizedLeaf sizedTau 1536 innerPoint low packing t.salts c tables
    let ms := (Format.maskedSession numberCodec 128 digestCodec 512 (shape)).write m
    (∀ v ∈ ms, v.length ≤ limit) →
      (Endpoint.runAgainst verifier prover (projectedMaskedVerifier (shape) limit c)
        (maskedBits toy statement least opening r)).any Prod.fst =
      verifyMasked setup statement nativePath sizedTau (maskedChallengeTape (shape) c) ms := by
  intro c r t tables made m ms fits
  have delivered : projectedMaskedReplies (shape) limit (maskedBits toy statement least opening r) c = some ms := by
    refine (projectedMaskedReplies_iff toy statement least limit opening r c (maskedSessionCoins_fit _) ms).mpr
      ⟨?_,?_,fits⟩
    · intro stop
      rw [IOP.proveMasked,ite_eq_left stop] at made
      contradiction
    · rw [table_eq,IOP.proveMasked] at made
      split at made
      · contradiction
      dsimp only at made
      split at made
      · contradiction
      injection made with eq
      simp only [ms,m,compiledMaskedResponse,← eq,t]
  rw [projectedMaskedVerifier_native setup statement limit _ c,delivered,Option.any_some]

end Constructions.FlockTyped.Example
