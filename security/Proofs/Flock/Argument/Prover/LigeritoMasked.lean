import Proofs.Flock.Argument.Prover.Ligerito
import Proofs.Flock.Claims.Complete.Zk.Ligerito
import evidence.Constructions.Flock.Prover.OpenMasked

/-!
# The masked opening is the deployed prover model's

`openFrom` (`evidence/Constructions/Flock/Prover/OpenSteps.lean`) from masked level 0's start (`maskedStart`,
`OpenMasked.lean`) is what the deployed model's masked Ligerito prover (`FlockComplete.ligeritoPZk`) returns in the pure
session, with level 0's hiding messages and the lane phase's record, at coins where the pair's are independent.
-/

set_option autoImplicit false

namespace FlockArgument.Prover

open Flock Transcript
open FlockComplete (PS LP LigState asksS)
open FlockComplete.Replay.Lg (cfOf)
open Verity.Flock.Argument.Prover
open Verity.Flock.Argument.Verifier (lvl remaining positions_size)

variable {L : ℕ} (resp : ℕ → Hash.Msg) (nonce : ℕ → ℕ → UInt64) (ms : MerkleScheme) (mk : Masking)

attribute [local irreducible] Sent.draw

theorem maskMsg_eq (j : ℕ) (m : F256 × F256) : FlockComplete.maskMsg mk.lay mk.h j m = maskMsg mk j m := rfl
theorem dotK_eq : FlockComplete.dotK = dotK := rfl

theorem maskedLanes_succ (tape : Tape) (j : ℕ) (f : Front) :
    maskedLanes mk tape (j + 1) f =
      (maskedLane mk tape j (maskedLanes mk tape j f).1, (maskedLanes mk tape j f).2.push (laneCoin tape (maskedLanes mk tape j f).1.sent)) := by
  simp [maskedLanes, List.range'_concat]

/-- **The masked opening is the deployed prover model's.** Run in the pure session from a transcript at which `L + k`
bodies have been sent, at coins where the pair's are independent, the modelled masked Ligerito prover returns the
shared opening from masked level 0's start, with level 0's hiding messages and the lane phase's record, and ends at the
opening's transcript. -/
theorem ligeritoPZk_opening (h : ByteArray → ByteArray) (hashed : Hashed h ms) (sch : Schedule)
    (levels : 2 ≤ sch.levels.size) (k0 : 1 ≤ sch.k0) (T : F128) (cm : Committed) (g basis : Array F128)
    (salt : ℕ → ℕ → ByteArray) (t : Transcript)
    (go : stopped mk sch (cfOf resp L) T cm.cap g basis t = false) (l : Array Hash.Msg) (hl : l.size = L + t.k) :
    ∃ l' : Array Hash.Msg,
      l'.size = L + (maskedOpening mk ms sch (cfOf resp L) (fitted ms sch salt) T cm g basis t).2.k ∧
      ((FlockComplete.ligeritoPZk (asksS resp) (Hashes.ofSha512 h) ms sch T cm.model g basis mk.lay mk.h mk.rep mk.tPad
        mk.extra mk.lanePad salt nonce).run t).go l =
        (.ok (((maskedOpening mk ms sch (cfOf resp L) (fitted ms sch salt) T cm g basis t).1, (maskedStart mk sch (cfOf resp L) T cm.cap g basis t).msgs,
          (maskedStart mk sch (cfOf resp L) T cm.cap g basis t).record), (maskedOpening mk ms sch (cfOf resp L) (fitted ms sch salt) T cm g basis t).2), l') := by
  unfold FlockComplete.ligeritoPZk
  rw [absorb_go _ (fun t => ⟨_, Flock.RecAlgebra.label_eq _ t⟩), absorb_go _ (fun t => ⟨_, Flock.RecAlgebra.absorbF_eq _ t⟩),
    absorb_go _ (fun t => ⟨_, Flock.RecAlgebra.absorbBytes_eq _ t⟩), absorb_go _ (fun t => ⟨_, Flock.RecAlgebra.label_eq _ t⟩)]
  simp only [mleF_eq, roundPoly_eq, embedF_eq, addScaled_eq, foldK_eq, splitK_eq, liftU_eq, maskMsg_eq, dotK_eq]
  refine Does.run (L := L)
    (f := ⟨embedded g, embedded basis, (((({ transcript := t } : Sent).put (label "flock-ligerito-basis-f256-split-v0")).put
      (absorbF T)).cap cm.cap).put (label Zk.LABEL_OPEN)⟩) (f' := endF ms (cfOf resp L) sch (fitted ms sch salt) cm (maskedStart mk sch (cfOf resp L) T cm.cap g basis t).front)
    (b := ((topped ms (cfOf resp L) sch (fitted ms sch salt) cm (maskedStart mk sch (cfOf resp L) T cm.cap g basis t).front).caps, below (topped ms (cfOf resp L) sch (fitted ms sch salt) cm (maskedStart mk sch (cfOf resp L) T cm.cap g basis t).front),
      (lastLevel ms (lvl sch (sch.levels.size - 1)) (cfOf resp L) (topped ms (cfOf resp L) sch (fitted ms sch salt) cm (maskedStart mk sch (cfOf resp L) T cm.cap g basis t).front)).1,
      opened0 ms (cfOf resp L) sch (fitted ms sch salt) cm (maskedStart mk sch (cfOf resp L) T cm.cap g basis t).front, (maskedStart mk sch (cfOf resp L) T cm.cap g basis t).msgs,
      (maskedStart mk sch (cfOf resp L) T cm.cap g basis t).record.challenges, (maskedStart mk sch (cfOf resp L) T cm.cap g basis t).record.rho,
      (maskedClaimCoin mk (cfOf resp L) sch.n T cm.cap g t).1.getD 0 0, maskedValue mk (cfOf resp L) sch.n T cm.cap g t))
    (P := fun r => ∃ l' : Array Hash.Msg, l'.size = L + (maskedOpening mk ms sch (cfOf resp L) (fitted ms sch salt) T cm g basis t).2.k ∧
      r = (.ok (((maskedOpening mk ms sch (cfOf resp L) (fitted ms sch salt) T cm g basis t).1, (maskedStart mk sch (cfOf resp L) T cm.cap g basis t).msgs,
          (maskedStart mk sch (cfOf resp L) T cm.cap g basis t).record), (maskedOpening mk ms sch (cfOf resp L) (fitted ms sch salt) T cm g basis t).2), l'))
    ?_ hl ?_
  rotate_left
  · intro l' hl'
    refine ⟨l', hl', ?_⟩
    obtain ⟨ps, hps⟩ := climbed_proofs ms (cfOf resp L) sch (fitted ms sch salt) (risen ms (cfOf resp L) sch (fitted ms sch salt) cm (maskedStart mk sch (cfOf resp L) T cm.cap g basis t).front) _ rfl (sch.levels.size - 2)
    have e0 : (topped ms (cfOf resp L) sch (fitted ms sch salt) cm (maskedStart mk sch (cfOf resp L) T cm.cap g basis t).front).proofs[0]! = opened0 ms (cfOf resp L) sch (fitted ms sch salt) cm (maskedStart mk sch (cfOf resp L) T cm.cap g basis t).front := by
      rw [topped, hps, getElem!_pos _ 0 (by simp), Array.getElem_append_left (by simp)]
      simp only [askedOf, asked_eq, List.getElem_toArray, List.getElem_cons_zero]
      rfl
    have ec : climbedFrom ms sch (cfOf resp L) (fitted ms sch salt) cm (maskedStart mk sch (cfOf resp L) T cm.cap g basis t).front = topped ms (cfOf resp L) sch (fitted ms sch salt) cm (maskedStart mk sch (cfOf resp L) T cm.cap g basis t).front := rfl
    show (Except.ok ((_, _, _), _), l') = (Except.ok ((proofOf cm _ _, _, _), _), l')
    rw [ec, proofOf, e0]
    rfl
  refine (Does.sampleVec resp _ _).bind (Does.value _ ?_)
  refine (Does.powB nonce _).bind ((Does.sample resp _).bind ((Does.update _ _ rfl).bind ((Does.get _).bind
    ((Does.sendMsg _ _).bind (Does.start (f' := (maskedBegin mk (cfOf resp L) sch.n T cm.cap g basis t)) rfl ?_)))))
  refine (Does.loopTo (n := (sch.k0 - 1)) (R := sch.k0) (C := fun j => (maskedLanes mk (cfOf resp L) j (maskedBegin mk (cfOf resp L) sch.n T cm.cap g basis t)).1)
    (S := fun j => ((maskedLanes mk (cfOf resp L) j (maskedBegin mk (cfOf resp L) sch.n T cm.cap g basis t)).2, ((0 : F256), (0 : F256)), (default : Zk.Level0Msgs)))
    (s := ((maskedStart mk sch (cfOf resp L) T cm.cap g basis t).record.challenges, (maskedStart mk sch (cfOf resp L) T cm.cap g basis t).record.rho,
      (maskedStart mk sch (cfOf resp L) T cm.cap g basis t).msgs)) (f := (maskedStart mk sch (cfOf resp L) T cm.cap g basis t).front)
    _ (by omega) _ rfl ?each ?top).bind ?rest
  case each =>
    intro j hj
    rw [maskedLanes_succ]
    refine (Does.sampleK resp _).bind ((Does.update _ _ rfl).bind ?_)
    refine Does.ite (fun hc => absurd hc (by simp; omega)) (fun _ => ?_)
    exact (Does.get _).bind ((Does.sendMsg _ _).bind (Does.pure _ _))
  case top =>
    refine (Does.sampleK resp _).bind ((Does.tables _ _ (lastWord (cfOf resp L) (maskedLanes mk (cfOf resp L) (sch.k0 - 1) (maskedBegin mk (cfOf resp L) sch.n T cm.cap g basis t)).1)
      (lastWeight (cfOf resp L) (maskedLanes mk (cfOf resp L) (sch.k0 - 1) (maskedBegin mk (cfOf resp L) sch.n T cm.cap g basis t)).1) rfl).bind ?_)
    refine Does.ite (fun _ => ?_) (fun hc => absurd (by simp; omega) hc)
    refine (Does.get _).bind ((Does.absorb _ (fun t => ⟨_, Flock.RecAlgebra.absorbSlice_eq _ t⟩) _).bind
      ((Does.absorb _ (fun t => ⟨_, Flock.RecAlgebra.absorbSlice_eq _ t⟩) _).bind
      ((Does.sampleK resp _).bind ((Does.sampleK resp _).bind ?_))))
    refine Does.ite (fun hc => absurd (hc.symm.trans go) (by decide)) (fun _ => ?_)
    refine (Does.absorb _ (fun t => ⟨_, Flock.RecAlgebra.label_eq _ t⟩) _).bind
      ((Does.absorb _ (fun t => ⟨_, Flock.RecAlgebra.absorbSlice_eq _ t⟩) _).bind
      ((Does.absorb _ (fun t => ⟨_, Flock.RecAlgebra.absorbSlice_eq _ t⟩) _).bind ?_))
    refine (Does.tables _ _ (embedded (split (blindedWord mk (cfOf resp L) (maskedLanes mk (cfOf resp L) (sch.k0 - 1) (maskedBegin mk (cfOf resp L) sch.n T cm.cap g basis t)).1)))
      (lifted (lastWeight (cfOf resp L) (maskedLanes mk (cfOf resp L) (sch.k0 - 1) (maskedBegin mk (cfOf resp L) sch.n T cm.cap g basis t)).1)) rfl).bind ((Does.get _).bind ((Does.sendMsg _ _).bind ?_))
    exact Does.pure _ _
  case rest =>
    refine (Does.get _).bind ?_
    opening_tail ((maskedStart mk sch (cfOf resp L) T cm.cap g basis t).front)

end FlockArgument.Prover
