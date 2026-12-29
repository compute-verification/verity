import Proofs.Constructions.Flock.Prover.Session
import Proofs.Constructions.Flock.Complete.Built
import Proofs.Constructions.Flock.Masked.Setup

/-!
# The deployed sessions are their graphs' evaluations

What `sessionP_graph` and `sessionPZk_graph` ask of a session holds of every setup the executable accepts
(`Plain.setup`, `Masked.setup`): one table, its leaves hashed by a registered scheme, and a known number of claims. So
at every setting `Session.setting` or `Masked.setting` returns, the honest prover's session is the one graph evaluated, then
printed, with no premise beyond the completeness headlines' on the profile.
-/

set_option autoImplicit false

namespace FlockArgument.Prover

open Flock Transcript FlockSoundness
open Verity.Flock.Argument (Setting)
open Verity.Flock.Argument.Prover

variable {C : Type} (ch : Channel C) (trs : Array Trace) {p : Verity.Flock.Plain.Profile} {sample : Lean.Json}
  {spec : SessionSpec} {t : Stmt}

/-- What the prover's session asks of the one table a setup returns. -/
structure Deployed (spec : SessionSpec) (t : Stmt) : Prop where
  whole : spec.tables.size = 1
  named : (Setup.ofCircuit t).merkle.Named

/-- Any statement the hidden setup returns is one table under the tags' leaf. -/
theorem deployed_of_hidden {tg : Tags} (leaf : tg.merkleLeaf = "hm96-sha512/v1") {cf pf : ByteArray} {coins : Flock.Coins}
    {tables : List (String × ByteArray)} {sample partition : Option Lean.Json} {program : Option ByteArray}
    (h : Stmt.setupHidden tg cf pf coins tables sample partition program = .ok t) (same : spec = t.spec) :
    Deployed spec t := by
  subst same
  refine ⟨rfl, ?_⟩
  change t.merkle.Named
  rw [Discharge.Hidden.setupHidden_hm96 leaf h]
  exact named_hm96

/-- **Every plain setup is.** -/
theorem deployed_plain (hT : PlainTags p.files.tags) (hc : p.files.count ≤ 1)
    (h : Verity.Flock.Plain.setup p sample = .ok (spec, t)) : Deployed spec t :=
  have ok := setupWith_ok (tg := fun i => i.tags) hT.hidden hT.hm96 hc h
  deployed_of_hidden hT.leaf ok.2.1 ok.2.2

/-- **Every masked setup is.** -/
theorem deployed_masked (hT : PlainTags p.files.tags) (hc : p.files.count ≤ 1)
    (h : Verity.Flock.Masked.setup p sample = .ok (spec, t)) : Deployed spec t :=
  have leaf : (Verity.Flock.Masked.tags p.files).merkleLeaf = "hm96-sha512/v1" := hT.leaf
  have ok := Masked.masked_setupHidden hT hc h
  deployed_of_hidden leaf ok.1 ok.2.1

theorem counted_one (spec : SessionSpec) (t : Stmt) : Counted spec #[Setup.ofCircuit t] (linksOf spec #[t]) := by
  simpa using counted_circuits spec #[t]

theorem Deployed.each (d : Deployed spec t) : ∀ i < (#[Setup.ofCircuit t] : Array Setup).size,
    (#[Setup.ofCircuit t] : Array Setup)[i]!.merkle.Named := by
  intro i hi
  obtain rfl : i = 0 := by simpa using hi
  exact d.named

/-- **At every setting `Session.setting` returns, Flock's honest session is its graph evaluated, then printed.** -/
theorem setting_sessionP {bound : ℕ} {s : Setting} (h : Verity.Flock.Argument.setting p sample bound = .ok s)
    (hT : PlainTags s.profile.files.tags) (hc : s.profile.files.count ≤ 1) :
    ∃ t, Verity.Flock.Plain.setup s.profile s.sample = .ok (s.spec, t) ∧ ∀ (tape : FlockComplete.Tape),
      FlockComplete.sessionP ch (Hashes.ofSha512 Sha512.hash) s.spec #[Setup.ofCircuit t] trs tape =
        graphSession plainProofs #[Setup.ofCircuit t] plainSchedule (fun schs =>
            plainSession ch s.spec #[Setup.ofCircuit t] (linksOf s.spec #[t]) schs tape.salt) trs >>= fun r =>
          printed (Hashes.ofSha512 Sha512.hash) s.spec (fun i n => FlockVBridge.Family.encodeProof
            (FlockComplete.shapeOf (#[Setup.ofCircuit t] : Array Setup)[i]! r.1[i]! n)) r.2 := by
  obtain ⟨t, -, hs, -⟩ := settingWith_ok Verity.Flock.Plain.ops h
  have d := deployed_plain hT hc hs
  exact ⟨t, hs, fun tape => sessionP_graph ch s.spec _ trs (fun i hi => hashed_named _ (d.each i hi)) d.whole
    (counted_one s.spec t) tape⟩

/-- **At every setting `Masked.setting` returns, masked Flock's honest session is the same graph's evaluation at the masked
party, then printed**, for every mask-slot word list. -/
theorem setting_sessionPZk {bound : ℕ} {s : Setting} (h : Verity.Flock.Masked.setting p sample bound = .ok s)
    (hT : PlainTags s.profile.files.tags) (hc : s.profile.files.count ≤ 1) :
    ∃ t, Verity.Flock.Masked.setup s.profile s.sample = .ok (s.spec, t) ∧ ∀ (words : Array (List ℕ)) (tape : TapeZk),
      FlockComplete.sessionPZk ch (Hashes.ofSha512 Sha512.hash) s.spec #[Setup.ofCircuit t] words trs tape =
        graphSession maskedProofs #[Setup.ofCircuit t] maskedSchedule (maskedSession ch s.spec #[Setup.ofCircuit t]
            (linksOf s.spec #[t]) tape fun i points => FlockComplete.MaskRank.maskRankOk points words[i]!) trs >>= fun r =>
          printed (Hashes.ofSha512 Sha512.hash) s.spec (fun i n => FlockSoundness.Discharge.ZkView.encZk
            (FlockComplete.shapeZk (#[Setup.ofCircuit t] : Array Setup)[i]! r.1[i]!.1 n)) r.2 := by
  obtain ⟨t, -, hs, -⟩ := settingWith_ok Verity.Flock.Masked.ops h
  have d := deployed_masked hT hc hs
  exact ⟨t, hs, fun words tape => sessionPZk_graph ch s.spec _ trs d.each d.whole (counted_one s.spec t) words tape⟩

/-- **The deployed profile's files satisfy what the headlines ask of a profile.** -/
theorem inputs_circuit {circuit publicFile partition program : ByteArray} {i : Witness.Inputs}
    (h : Verity.Flock.Plain.inputs circuit publicFile partition program = .ok i) : PlainTags i.tags ∧ i.count ≤ 1 := by
  unfold Verity.Flock.Plain.inputs at h
  rw [show Tags.byName? "verity/flock-circuit" = some Tags.circuit from rfl] at h
  dsimp only at h
  have done : ∀ {x : V Lean.Json}, (x >>= fun j => (pure ⟨Tags.circuit, circuit, publicFile, 1, [], some j, some program⟩ :
      V Witness.Inputs)) = .ok i → PlainTags i.tags ∧ i.count ≤ 1 := fun h => by
    obtain ⟨j, -, h⟩ := except_bind_ok h
    cases h
    exact ⟨⟨rfl, rfl, rfl, rfl, rfl, rfl⟩, le_rfl⟩
  split at h
  · cases h
  · split at h
    · exact done h
    · cases h

end FlockArgument.Prover
