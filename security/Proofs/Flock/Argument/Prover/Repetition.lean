import Proofs.Flock.Argument.Prover.RingSwitch
import Proofs.Flock.Argument.Prover.LigeritoMasked
import Proofs.Flock.Argument.Prover.Inner
import Proofs.Flock.Claims.Complete.Zk.Session
import evidence.Constructions.Flock.Prover.Repetition

/-!
# One repetition is the deployed prover model's

`repetition` (`evidence/Constructions/Flock/Prover/Repetition.lean`) at `plainSide` is plain Flock's honest repetition
(`FlockComplete.repP`), and at `maskedSide` masked Flock's (`repPZk`), each run on a channel's answers.
-/

set_option autoImplicit false

namespace FlockArgument.Prover

open Flock Transcript
open Verity.Flock.Argument.Prover hiding tableOf
open Verity.Flock.Argument.Verifier (maskedReducing)

variable {C : Type} (ch : Channel C) (st : Setup) (sch : Schedule)

theorem basisVals_eq (sws : Array Switched) (l : Nat) : FlockComplete.basisVals sws l = basisOf l sws := rfl

theorem bare_map {α β : Type} (x : OM C α) (k : α → β) : bare (x >>= fun a => pure (k a)) = bare x >>= fun a => pure (k a) := by
  refine StateT.ext fun t => ?_
  simp only [bare_run, StateT.run_bind, StateT.run_pure, map_eq_pure_bind, bind_assoc, pure_bind]

/-- **Plain Flock's repetition is the program at `plainSide`.** -/
theorem repP_eq {hs : Hashes (StateT C V)} (hashed : Hashed hs st.merkle) (levels : 2 ≤ sch.levels.size)
    (tr : FlockComplete.Trace) (g : Array F128) (cm : Committed) (extras : Array Claim) (prior : Array (List F128))
    (salt : Nat → Nat → ByteArray) (nonce : Nat → Nat → UInt64) :
    FlockComplete.repP (asksOf ch) hs st sch tr g cm.model extras salt nonce =
      repetition ch st sch (plainSide ch st sch (fitted st.merkle sch salt)) (tableOf tr) g cm prior extras := by
  unfold FlockComplete.repP
  simp only [repetition, phases, plainSide, reduce, switchPhase_none, basisVals_eq, bare_map,
    ligeritoP_opening ch nonce st.merkle sch hashed levels, bind_assoc, pure_bind]
  rw [show FlockComplete.zerocheckP (asksOf ch) st.m st.digest (FlockComplete.flat cm.model.cap) tr = _ from
    zerocheckP_eq ch (maskedReducing st) (flatCap cm) tr]
  refine bind_congr fun z => ?_
  rw [show FlockComplete.lincheckP (asksOf ch) st.fold st.m tr z.2 = _ from lincheckP_eq ch (maskedReducing st) tr z.2]
  refine bind_congr fun l => ?_
  rw [ringSwitchP_eq ch clear tr _ fun _ _ => rfl]
  rfl

/-- Two lifted steps are one. -/
theorem lift_two {α β γ δ : Type} (x : V α) (y : α → V β) (f : α → β → γ) (K : γ → PM C δ) :
    ((StateT.lift (monadLift x) : PM C α) >>= fun a => (StateT.lift (monadLift (y a)) : PM C β) >>= fun b => K (f a b)) =
      liftM (x >>= fun a => y a >>= fun b => pure (f a b)) >>= K := by
  cases x with
  | error => rfl
  | ok a =>
    change ((StateT.lift (monadLift (y a)) : PM C β) >>= fun b => K (f a b)) = liftM (y a >>= fun b => pure (f a b)) >>= K
    cases y a <;> rfl

/-- **Masked Flock's repetition is the same program at `maskedSide`.** -/
theorem repPZk_eq (named : st.merkle.Named) (levels : 2 ≤ sch.levels.size) (mk : Masking) (dom : ByteArray)
    (tr : FlockComplete.Trace) (g : Array F128) (cm : Committed) (extras : Array Claim) (pads : Pads) (ic : Padded)
    (layout : mk.lay = Zk.PadLayout.new st.m st.kLog sch.k0) (same : mk.h = pads.h)
    (salt : Nat → Nat → ByteArray) (nonce : Nat → Nat → UInt64) (prior : Array (List F128)) (words : List Nat) :
    FlockComplete.repPZk (asksOf ch) (Hashes.ofSha512 Sha512.hash) st sch mk.tPad mk.rep dom tr g cm.model extras pads.model
        ic.model mk.extra mk.lanePad salt nonce prior words =
      repetition ch st sch (maskedSide ch st sch (fitted st.merkle sch salt) mk
        (fun points => FlockComplete.MaskRank.maskRankOk points words) dom pads ic) (tableOf tr) g cm prior extras := by
  unfold FlockComplete.repPZk
  simp only [← layout, show pads.model.h = mk.h from same.symm, repetition, phases, maskedSide, reduce, switchPhase, basisVals_eq, closing,
    ligeritoPZk_opening ch nonce st.merkle sch mk (hashed_named st.merkle named) levels, bind_assoc, pure_bind]
  rw [show FlockComplete.zerocheckPZk (asksOf ch) st.m st.digest (FlockComplete.flat cm.model.cap) ic.model.root mk.lay mk.h tr = _ from
    zerocheckPZk_eq ch (maskedReducing st) (flatCap cm) ic.root mk.lay mk.h tr]
  refine bind_congr fun z => ?_
  rw [show FlockComplete.lincheckPZk (asksOf ch) st.fold st.m mk.lay mk.h tr z.2 = _ from
    lincheckPZk_eq ch (maskedReducing st) mk.lay mk.h tr z.2]
  refine bind_congr fun l => ?_
  rw [show (FlockComplete.rankCheckP st.m st.kLog prior words : PM C Unit) = _ from
    rankCheckP_eq (maskedReducing st) prior words]
  simp only [bind_assoc]
  refine bind_congr fun t => bind_congr fun _ => ?_
  rw [ringSwitchP_eq ch (behind mk.lay mk.h) tr _ fun _ _ => rfl]
  refine bind_congr fun s => bind_congr fun o => bind_congr fun t => ?_
  refine (lift_two _ _ (fun (r : Zk.Replayed × Transcript) (lanes : Array (String × Zk.Lin)) => r.1.cons ++
      #[("ring switch ab", r.1.abValue.addConst (Zk.claimCheck r.1.claims[0]! s.1[0]!)),
        ("ring switch c", r.1.cValue.addConst (Zk.claimCheck r.1.claims[1]! s.1[1]!))] ++ lanes)
    (fun cons => FlockComplete.innerP (asksOf ch) (Hashes.ofSha512 Sha512.hash) mk.lay pads.model ic.model z.1.finalC
      cons >>= fun inner => pure
      (⟨proofFrom st.merkle sch cm ⟨z.1, l.1, z.2, l.2⟩ s o.1, o.2.1, inner⟩ : Zk.ZkProof))).trans ?_
  refine bind_congr fun cons => ?_
  rw [innerP_inner]
  rfl

end FlockArgument.Prover
