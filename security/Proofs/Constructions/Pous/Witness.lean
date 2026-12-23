import Proofs.Constructions.Pous.Sound
import Proofs.Constructions.Pous.Complete

/-!
# PoUS: which hypotheses hold together with an accept

Each headline's hypotheses, checked against an accepted run.

* `verify_certified`: `verify` accepts the certified honest case at the deployed point, or its own data holds a SHA-512
  collision (`PlayCollision`), under `PrimeP16448`. So `sound` and `relation_or_break` speak of a nonempty event, and
  `complete`'s and `accepted_of_verify`'s hypotheses hold there.
* `IndexCoin`, the index–coin step, is not part of `Instantiates` (`instantiates_iff`): `not_indexCoin` refutes it
  at the certified honest witness, which meets `Instantiates` and every other premise of `storage`;
  `zeroAudit_indexCoin` and `zeroAudit_accepts` meet it with an accept only at an audit whose challenger runs a session
  at the one coin that draws block 0 every round.
* The list's point (`listPoint`, `tools/verity/configurations/onsite_list.toml`, lines 33 to 35: `k = 8`,
  `limit_ns = 3000000`, 3 segments of 3 blocks of 16,448 bits): `certify_list` (an accept publishes `certified` false and
  0 bits), `list_outside` (no PoUS statement covers it), `list_refusals` (the registered certificate's gate refuses it
  twice), `list_rounds` (the per-round chain at `k = 8` gives at least `7/10`) and `list_drop_one` (a store keeping 8 of
  the 9 blocks, within the state bound, is never challenged on the dropped one with probability `(8/9)^8 > 38/100`).
-/

set_option autoImplicit false
set_option exponentiation.threshold 20000

namespace Verity.Constructions.Pous

open _root_.Pous _root_.Pous.EndToEnd _root_.Pous.Period PousVerifier PousVerifier.Properties MemoryAttester
open Pous.Period.SecurityProofs (certifiedAudit certifiedPublic certifiedCommitment certifiedStore certifiedRecord
  certifiedSalt certifiedPrivateKey PlayCollision playStrings certified_setup_accepts certified_run_accepts
  certified_not_break certified_of)
open PousVerifier.Properties.SecurityProofs.Accepts (keyPrefix keysOk_or_collision pad128_size setupDigests KeysOk)
open scoped ENNReal

/-! ## An accept -/

/-- The certified case's parameters: the deployed point, the honest session id, the certified key trusted. -/
noncomputable def certifiedParams : RunProtocol.Params :=
  ⟨Run.DEPLOYED, Pous.EndToEnd.SecurityProofs.Honest.honestSid, #[certifiedPrivateKey.publicKey]⟩

/-- The certified case's evidence: setup's digest table, the signed session, and setup's commitment and `C*`. -/
noncomputable def certifiedEvidence : RunProtocol.Evidence :=
  ⟨setupDigests certifiedSalt, certifiedRecord, ⟨certifiedCommitment, certifiedStore⟩⟩

/-- Setup accepts the certified store and the composed check its session, under the store's keys. -/
theorem certified_accepted (prime : P2.Assumptions.PrimeP16448) (hk : KeysOk (keyPrefix certifiedSalt))
    (ω : Unit × Unit × ((ringRO (2 ^ 19) 16448 (2 ^ 16448 - 21065)).Ω × HmCoins × Streams)) :
    certifiedAudit.Accepts ω := by
  change SetupProtocol.check P2.Params.deployed certifiedCommitment certifiedStore = .accept certifiedPublic () ∧
    Run.check [certifiedPrivateKey.publicKey] certifiedPublic (setupDigests certifiedSalt) certifiedRecord
      Pous.EndToEnd.SecurityProofs.Honest.honestSid = .ok ()
  exact ⟨certified_setup_accepts prime hk, certified_run_accepts⟩

/-- The store's keys exist, or the play holds a collision. -/
theorem keysOk_or_play : KeysOk (keyPrefix certifiedSalt) ∨ PlayCollision certifiedAudit := by
  rcases keysOk_or_collision (keyPrefix certifiedSalt) (pad128_size _) with hk | ⟨a, ha, b, hb, hab, heq⟩
  · exact .inl hk
  · obtain ⟨x⟩ := (ringRO (2 ^ 19) 16448 (2 ^ 16448 - 21065)).nonemptyΩ
    refine .inr ⟨((), (), x, default, default), a, ?_, b, ?_, hab, heq⟩
    · simp [playStrings, certifiedAudit, certifiedCommitment, ha]
    · simp [playStrings, certifiedAudit, certifiedCommitment, hb]

/-- **`verify` accepts a case**: the certified honest case at the deployed point, publishing `certify` of it, or the
case's own data holds a SHA-512 collision. Under `PrimeP16448`, open in Lean. -/
theorem verify_certified (prime : P2.Assumptions.PrimeP16448) :
    verify certifiedParams certifiedPublic certifiedEvidence = .accept (RunProtocol.certify Run.DEPLOYED) Run.DEPLOYED ∨
      PlayCollision certifiedAudit := by
  rcases keysOk_or_play with hk | h
  · obtain ⟨x⟩ := (ringRO (2 ^ 19) 16448 (2 ^ 16448 - 21065)).nonemptyΩ
    have ha : Accepted [certifiedPrivateKey.publicKey] certifiedCommitment certifiedStore certifiedPublic
        (setupDigests certifiedSalt) certifiedRecord Pous.EndToEnd.SecurityProofs.Honest.honestSid :=
      certified_accepted prime hk ((), (), x, default, default)
    exact .inl (complete certifiedParams certifiedPublic certifiedEvidence
      ((RunProtocol.accepts_iff _ _ _ _ _ _ _ _ _).1 ((RunProtocol.accepts_deployed _ _ _ _ _ _ _).2 ha)))
  · exact .inr h

/-! ## The instantiation -/

/-- A stream of zeros but byte 10, which is `b`: the sampler reads it as index `b`. -/
def streamAt (b : Fin 256) : Bytes DRAW_BYTES := fun i => if i.val = 10 then b else 0

theorem draw_streamAt (b : Fin 256) :
    FlockSoundness.Randomness.uniformOn (2 ^ 19) (bytesOf (streamAt b)) = some b.val := by
  rw [EndToEnd.SecurityProofs.uniformOn_split]
  congr 1
  refine (EndToEnd.SecurityProofs.split_fst (streamAt b)).trans ?_
  simp [streamAt]

/-- **The index–coin step is false of the certified honest witness**, which meets every premise of `storage`
(`honest_storage`): its challenger records index 0 in every round at every coin, and a coin whose streams read index 1
certifies the period. So `IndexCoin` is no premise of the deployed guarantee's honest case. Under `PrimeP16448`, or the
play holds a collision. -/
theorem not_indexCoin (prime : P2.Assumptions.PrimeP16448) :
    ¬ IndexCoin certifiedAudit ∨ PlayCollision certifiedAudit := by
  rcases keysOk_or_play with hk | h
  · by_cases hcol : PlayCollision certifiedAudit
    · exact .inr hcol
    refine .inl fun hidx => ?_
    obtain ⟨ω⟩ := (ringRO (2 ^ 19) 16448 (2 ^ 16448 - 21065)).nonemptyΩ
    let x : (ringRO (2 ^ 19) 16448 (2 ^ 16448 - 21065)).Ω × HmCoins × Streams := (ω, default, fun _ => streamAt 1)
    have hc := certified_of certifiedAudit (certified_accepted prime hk ((), (), x)) (certified_not_break hk _ hcol)
    have hsid : certifiedAudit.sid.size = 32 := by
      simpa [certifiedAudit, Pous.EndToEnd.SecurityProofs.Honest.honestSid] using
        Pous.EndToEnd.SecurityProofs.Honest.zeros_size 32
    obtain ⟨v, hv⟩ := EndToEnd.SecurityProofs.coinView_some certifiedAudit.sid hsid x.2.1 (fun _ => ⟨1, by norm_num⟩)
    obtain ⟨-, -, -, -, -, run, hrun, hcom, -⟩ := id hc
    have h1 := hidx ((), ()) x (fun _ => ⟨1, by norm_num⟩) v ⟨fun _ => draw_streamAt 1, hv⟩ hc run hrun hcom
      ⟨0, by norm_num⟩
    rw [certified_indices ((), (), x) run hrun] at h1
    simp at h1
  · exact .inr h

/-- The certified audit with a challenger that runs its session only at the coin whose every stream reads index 0. -/
noncomputable def zeroAudit : Audits Unit Unit :=
  { certifiedAudit with
    device := fun ω => @ite _ (∀ j, ω.2.2.2.2 j = streamAt 0) (Classical.propDecidable _) (certifiedAudit.device ω)
      ⟨fun _ => []⟩ }

/-- **`IndexCoin` holds of `zeroAudit`**: its challenger records index 0 every round, and only at the coin that draws it. -/
theorem zeroAudit_indexCoin : IndexCoin zeroAudit := by
  intro o x I v hD _ run hrun _ j
  by_cases h : ∀ j, x.2.2 j = streamAt 0
  · have hdev : zeroAudit.device (o.1, o.2, x) = certifiedAudit.device (o.1, o.2, x) :=
      ite_eq_left (h := Classical.propDecidable _) h
    rw [hdev] at hrun
    have hI : (I j).val = 0 := by
      have := hD.1 j
      rw [h j, draw_streamAt] at this
      exact (Option.some.inj this).symm
    rw [certified_indices (o.1, o.2, x) run hrun, hI]
    simp
  · have hdev : zeroAudit.device (o.1, o.2, x) = ⟨fun _ => []⟩ := ite_eq_right (h := Classical.propDecidable _) h
    rw [hdev] at hrun
    simp at hrun

/-- **`zeroAudit` accepts with no break** at its one coin, under `PrimeP16448`, or the certified play holds a
collision. With `zeroAudit_indexCoin`, `IndexCoin` holds together with an accept, at this degenerate audit only. -/
theorem zeroAudit_accepts (prime : P2.Assumptions.PrimeP16448) :
    (∃ ω, zeroAudit.Accepts ω ∧ ¬ zeroAudit.Break ω) ∨ PlayCollision certifiedAudit := by
  rcases keysOk_or_play with hk | h
  · by_cases hcol : PlayCollision certifiedAudit
    · exact .inr hcol
    obtain ⟨x⟩ := (ringRO (2 ^ 19) 16448 (2 ^ 16448 - 21065)).nonemptyΩ
    let ω : Unit × Unit × ((ringRO (2 ^ 19) 16448 (2 ^ 16448 - 21065)).Ω × HmCoins × Streams) :=
      ((), (), x, default, fun _ => streamAt 0)
    refine .inl ⟨ω, certified_accepted prime hk ω, fun hb => certified_not_break hk ω hcol ?_⟩
    have hdev : zeroAudit.device ω = certifiedAudit.device ω := ite_eq_left (h := Classical.propDecidable _) fun _ => rfl
    unfold Audits.Break at hb ⊢
    rw [hdev] at hb
    exact hb
  · exact .inr h

/-! ## The list's point -/

/-- The point onsite's list runs PoUS's check at (`onsite_list.toml`, `[params."verity/pous/p2/v4/run"]`). -/
def listPoint : Run.Point := ⟨⟨16448, 21065, 3, 3⟩, 8, 3000000⟩

/-- **An accept at the list's point certifies nothing**: no certificate covers 9 blocks, so `certify` publishes
`certified` false, error 0 and 0 bits. -/
theorem certify_list : RunProtocol.certify listPoint = ⟨false, ⟨0, 1⟩, 0⟩ := rfl

/-- **No PoUS statement is about the list's point**: 9 blocks and 8 rounds, where `storage` is at `2^19` blocks and 105
rounds, the per-period guarantee at any point (`PeriodHeldAt`) from `2^19` blocks, and every ring game at 105 rounds. -/
theorem list_outside : listPoint.params.blocks = 9 ∧ 9 < 2 ^ 19 ∧ listPoint.k = 8 ∧ Run.DEPLOYED.k = 105 := by
  decide

/-- **The registered certificate's gate refuses the list's audit twice**: `k = 8` is below its 105, and the 3 ms limit
fits 3 calls of `ROOT_CALL_NS`, where it covers none. -/
theorem list_refusals :
    listPoint.k < Certificate.CERT_K ∧ listPoint.limitNs / Certificate.ROOT_CALL_NS = 3 := by
  decide

/-- **The per-round chain at the list's 8 rounds**: the bound `(1 − p)^k + k·ε₀` that gives `1% + 2^-128` at `k = 105`
(`p = 43/1000`, `ε₀ = 2^-137`, `PousP2Rounds.floor_043_eps`) is above `7/10` at `k = 8`, even were the per-round floor
stated at 9 blocks, which it is not. -/
theorem list_rounds : (7 / 10 : ℝ) < (1 - 43 / 1000) ^ 8 + 8 * (2⁻¹ : ℝ) ^ 137 := by
  norm_num

/-- **Any bound at the list's point is above `38/100`**: a store that keeps 8 of the 9 blocks, `8 · 16,448` bits, fits
the state bound `⌊ρ · 9 · 16,448⌋`, answers by lookup every challenge but one to the dropped block, and 8 uniform
indices miss that block with probability `(8/9)^8`. -/
theorem list_drop_one :
    8 * 16448 ≤ 9 * 16448 * 18 / 19 ∧
      pr (fun I : Fin 8 → Fin 9 => ∀ j, I j ≠ 8) = (8 ^ 8 : ℝ≥0∞) / 9 ^ 8 ∧ 38 * 9 ^ 8 < 100 * 8 ^ 8 := by
  refine ⟨by norm_num, ?_, by norm_num⟩
  classical
  have hfil : (Finset.univ.filter fun I : Fin 8 → Fin 9 => ∀ j, I j ≠ 8) =
      Fintype.piFinset fun _ => Finset.univ.filter fun i : Fin 9 => i ≠ 8 := by
    ext I
    simp [Fintype.mem_piFinset]
  have hcard : (Finset.univ.filter fun i : Fin 9 => i ≠ 8).card = 8 := by decide
  rw [pr_def, hfil, Fintype.card_piFinset, hcard]
  simp only [Finset.prod_const, Finset.card_univ, Fintype.card_fin, Fintype.card_fun, Nat.cast_pow, Nat.cast_ofNat]

end Verity.Constructions.Pous
