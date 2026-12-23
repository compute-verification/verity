import Proofs.Constructions.Pous.Witness
import Proofs.Properties.Pous.TimedAudit

/-!
# PoUS's timed audit

`TimedAudit.verdict` (`pous-timed-audit READY.json LEAVES.bin AUDIT.json`) reads the challenger's setup file (the salt,
the scheme and its manifest), one 64-byte leaf digest a block and its audit document (the root, `Δ`, the RTT allowance,
the limit, `strict`, `k`, and each audit's challenge source with each answer's index, elapsed time and block), and
publishes `{"accepted", …}` with the StorageProfile. No configuration runs it: the GPU harness's timed audit
(`attester/timed_audit.py`) takes it as its verdict of record.

* `timed_sound`, **unconditional**: an accept establishes `TimedAuditAnswers` for every store `C` whose leaves have the
  document's root, or two strings the two trees hash collide (the deployed `timedAuditAccepts`).
* Against the run check: the document is the challenger's own and unsigned, so `TimedAuditAnswers` holds no key, no
  session id and no device: what the run check's `Answered` gets from `SignedByDevice`, the timed audit takes from
  whoever wrote the document. The two share the per-answer statement, `C*`'s leaf at the challenged index and within
  the limit (`LeafAnswered`): `timed_leafAnswered` is the timed audit's instance, `run_leafAnswered` the run check's.
* `TimedConverse` (open): an accept of every document meeting the relation. `timed_complete` is its caller.
* Its adapter to Core, `Core.timed_sound_of_run`, is `Adapter.lean`'s.
-/

set_option autoImplicit false

namespace Verity.Constructions.Pous

open Lean (Json)
open PousVerifier PousVerifier.Properties

/-- **The answers' shared statement**: each answer `(i, b, t)` is, by its leaf under `salt`, block `i` of `C*`, and it
took at most `limit`. -/
def LeafAnswered (salt : ByteArray) (bps : Nat) (C : Array (Array ByteArray)) (limit : Nat)
    (xs : List (Nat × ByteArray × Nat)) : Prop :=
  ∀ x ∈ xs, x.2.2 ≤ limit ∧ Merkle.packageLeaf salt (x.1 / bps) (x.1 % bps) x.2.1 = (leaves salt C)[x.1]!

/-- What the timed audit hashes for its two trees: the leaf file's and `C*`'s inner nodes. -/
def TimedBreak (ready : Json) (leafBytes : ByteArray) (C : Array (Array ByteArray)) : Prop :=
  ∃ x ∈ runStrings ready leafBytes C, ∃ y ∈ runStrings ready leafBytes C, x ≠ y ∧ Flock.Sha512.hash x = Flock.Sha512.hash y

/-- **The timed audit is sound**: an accept establishes `TimedAuditAnswers` for every store, or a break. No
assumption. -/
theorem timed_sound {ready : Json} {leafBytes : ByteArray} {doc : Json} (h : TimedAuditAccepted ready leafBytes doc)
    (C : Array (Array ByteArray)) : TimedAuditAnswers ready leafBytes doc C ∨ TimedBreak ready leafBytes C :=
  SecurityProofs.timedAuditAccepts ready leafBytes doc C h

/-- **The timed audit's instance of the shared statement**: in an accepted document's every audit, each answer, read as
(challenged index, block, elapsed), is `C*`'s block by its leaf, within `Δ + RTT`, for every `C*` of the store's block
count whose leaves have the document's root. -/
theorem timed_leafAnswered {ready : Json} {leafBytes : ByteArray} {doc : Json} {C : Array (Array ByteArray)}
    (h : TimedAuditAnswers ready leafBytes doc C) :
    ∃ (s : P2.Params) (salt root : ByteArray) (limit : Nat) (records : Array Json),
      TimedAudit.store ready = .ok (s, salt) ∧ doc.getObjVal? "records" = .ok (.arr records) ∧
      ((leaves salt C).size = s.blocks → Merkle.root (leaves salt C) = some root →
        ∀ rec ∈ records, ∃ (source : ByteArray) (answers : Array Json), HexAt rec "source" source ∧
          rec.getObjVal? "answers" = .ok (.arr answers) ∧
          ∀ j < answers.size, ∃ (block : ByteArray) (elapsed : Nat), HexAt answers[j]! "block" block ∧
            NatAt answers[j]! "elapsed_ns" elapsed ∧
            LeafAnswered salt s.blocksPerSegment C limit [(challenged s salt root source j, block, elapsed)]) := by
  obtain ⟨s, salt, root, delta, rtt, k, strict, records, hst, -, -, -, -, -, -, -, hrec, -, -, -, hall⟩ := h
  refine ⟨s, salt, root, delta + rtt, records, hst, hrec, fun hCs hCr rec hmem => ?_⟩
  obtain ⟨source, answers, hsrc, -, hans, -, hj⟩ := hall rec hmem
  refine ⟨source, answers, hsrc, hans, fun j hj' => ?_⟩
  obtain ⟨block, elapsed, -, hel, hblk, -, -, hle, -, hC⟩ := hj j hj'
  rw [getElem!_pos answers j hj']
  exact ⟨block, elapsed, hblk, hel, fun x hx => by
    rw [List.mem_singleton] at hx
    subst hx
    exact ⟨hle, hC hCs hCr⟩⟩

/-- A block of a shaped `C*` names its leaf. -/
theorem leaf_of_flat {ps : P2.Params} {C : Array (Array ByteArray)} (hS : Pous.EndToEnd.ShapedAt ps C)
    (hbps : 0 < ps.blocksPerSegment) (salt : ByteArray) {i : Nat} {b : ByteArray}
    (h : (Pous.EndToEnd.flat C)[i]? = some b) :
    (leaves salt C)[i]! = Merkle.packageLeaf salt (i / ps.blocksPerSegment) (i % ps.blocksPerSegment) b := by
  have hi : i = i / ps.blocksPerSegment * ps.blocksPerSegment + i % ps.blocksPerSegment :=
    (Nat.div_add_mod' i _).symm
  have hv := Nat.mod_lt i hbps
  have hf := Pous.EndToEnd.SecurityProofs.flat_getElem?At hS (i / ps.blocksPerSegment) (i % ps.blocksPerSegment) hv
  have hl := Pous.EndToEnd.SecurityProofs.leaves_getElem?At hS salt (i / ps.blocksPerSegment)
    (i % ps.blocksPerSegment) hv
  rw [← hi] at hf hl
  rw [hf] at h
  cases hs : C[i / ps.blocksPerSegment]? with
  | none => rw [hs] at h; cases h
  | some seg =>
    rw [hs, Option.bind_some] at h
    rw [hs, Option.bind_some, h, Option.map_some] at hl
    exact Pous.EndToEnd.SecurityProofs.getElem!_of_some hl

/-- **The run check's instance of the shared statement**: where its relation holds, the device's session that the
signed one records has every answer, read as (index, block, elapsed), `C*`'s block by its leaf, within its limit. -/
theorem run_leafAnswered {pt : Run.Point} {trusted : List ByteArray} {c : SetupProtocol.Commitment}
    {C : Array (Array ByteArray)} {pub : SetupProtocol.Public} {r : Run.ChallengePhaseRecord} {sid : ByteArray}
    {dev : MemoryAttester.Properties.Challengers} (h : Relation pt trusted c C pub r sid dev)
    (hbps : 0 < pt.params.blocksPerSegment) :
    ∃ run ∈ dev.sessions r.signed.publicKey, run.commitment = r.commitment ∧
      LeafAnswered pub.salt pt.params.blocksPerSegment C run.limitNs
        ((List.finRange (Pous.EndToEnd.answers run).length).map fun j =>
          (run.coins.indices[j.val]!, (Pous.EndToEnd.answers run)[j.val].block,
            (Pous.EndToEnd.answers run)[j.val].receiptNs - (Pous.EndToEnd.answers run)[j.val].sendNs)) := by
  obtain ⟨⟨hdec, -⟩, run, hrun, hcom, -, hon⟩ := h
  have hS := Pous.EndToEnd.SecurityProofs.shaped_ofAt hdec
  refine ⟨run, hrun, hcom, fun x hx => ?_⟩
  obtain ⟨j, -, rfl⟩ := List.mem_map.1 hx
  obtain ⟨hb, hs, hr⟩ := hon j j.isLt
  refine ⟨?_, (leaf_of_flat hS hbps pub.salt hb).symm⟩
  dsimp only
  omega

/-- **The converse of `timed_sound` (open)**: every document meeting `TimedAuditAnswers` for some store is accepted.
Neither proved nor refuted: the verdict also reads fields the relation does not fix (the order of its checks, each
answer's JSON shape). An honest document would need a P2 v4 `READY.json` with a 24-byte salt, `LEAVES.bin` the store's
leaves, the root their `Merkle.root`, `limit_ns` the sum of `Δ` and the allowance, a gate the certificate passes when
`strict`, and in each audit a nonempty `source` and `k` answers, each at `challenged`'s index with its block and a time
within the limit; building one in Lean needs SHA-512 evaluated at the store's size, which the kernel does not do. -/
def TimedConverse : Prop :=
  ∀ (ready : Json) (leafBytes : ByteArray) (doc : Json) (C : Array (Array ByteArray)),
    TimedAuditAnswers ready leafBytes doc C → TimedAuditAccepted ready leafBytes doc

/-- Completeness from the open converse. -/
theorem timed_complete (converse : TimedConverse) {ready : Json} {leafBytes : ByteArray} {doc : Json}
    {C : Array (Array ByteArray)} (h : TimedAuditAnswers ready leafBytes doc C) : TimedAuditAccepted ready leafBytes doc :=
  converse ready leafBytes doc C h

/-- The timed audit's decision as a bit: its `accepted` field. -/
def timedAccepted (ready : Json) (leafBytes : ByteArray) (doc : Json) : Bool :=
  match (TimedAudit.verdict ready leafBytes doc).getObjValD "accepted" with
  | .bool b => b
  | _ => false

theorem timedAccepted_iff (ready : Json) (leafBytes : ByteArray) (doc : Json) :
    timedAccepted ready leafBytes doc = true ↔ TimedAuditAccepted ready leafBytes doc := by
  unfold timedAccepted TimedAuditAccepted
  cases (TimedAudit.verdict ready leafBytes doc).getObjValD "accepted" <;> simp

end Verity.Constructions.Pous
