module

public import constructions.Wipe.Headline
meta import constructions.Wipe.Headline

/-! The wipe at the parameters of record, by evaluation: what an accept publishes, counted or not. The
    counted wipe is the same protocol at `counted := true` (`Toy.counted` runs it in `Honest.lean`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.Wipe
open Verity Rounds Rounds.Execution Constructions.Common

/-- Onsite's list: 4 labels of 512 bits, 3 reads, one tier of 256 bytes. -/
def listed : Params := {labels := 4, bits := 512, reads := 3, limit := 3000000, trusted := []}

/-- An H200 filled whole: 141 GiB of labels, 2906 reads, ratio 33, counted. -/
def h200 : Params :=
  {labels := 2365587456, bits := 512, reads := 2906, limit := 1000, trusted := [Toy.key], counted := true, ratio := 33}

-- Not counted: all 2,048 bits of memory may survive, certified false.
#guard published listed none = ⟨false, 2048⟩

-- Counted, with a count of e bits out: 39,068,035,213 + e bits, certified.
#guard samples 33 2906 && !samples 34 2906
#guard published h200 (some 8388608) = ⟨true, 39068035213 + 8388608⟩

-- Its declared memory, in bits, which `Fits` reads.
#guard memoryBits h200 = 1211180777472

/-- **The headline at an H200 filled whole**, for any scheme and devices, with e the count each run's
    verifier read. A server had one of at least 2^(39,068,035,213 + e) prior contents (the first term is
    3.2% of its 1.2 terabits): the runs accepted that keep it are at most the share
    2^-128 + (ε_labels + ε_reads)/den of the runs, and κ, the finder's success. COUNT. -/
theorem point {Z K : Type} (V : Device Z K) (S : Scheme) (session : Message) (zs : List Z) (unique : zs.Nodup)
    (secrets coins : List Message) (shaped : S.Shaped h200 secrets coins) (d : (Z × Message) × Message → Attesters)
    (fits : V.Fits h200)
    (count : ∀ w ∈ product (product zs secrets) coins,
      V.sent (V.fill w.1.1 (S.table h200 w.1.2)) ≤ (d w).egress ∧ (d w).egress < 2^64)
    (ε_labels ε_reads den : Nat) (labels : LabelsWithin V S h200 zs secrets coins ε_labels den)
    (reads : ReadsWithin V S h200 zs coins ε_reads den)
    (κ : Nat) (succeeds : hits (product (product zs secrets) coins) (Finder.Finds (V.findBreak S h200 session d)) ≤ κ) :
    hits (product (product zs secrets) coins) (fun w =>
      let d := (d w).drawn w.1.2 w.2
      let σ := V.strategy h200 w.1.1
      verdict S h200 σ PROVER d session = some [true] ∧
        (∃ e, reported σ S h200 d session = some e ∧ 2^(39068035213 + e) ≤ zs.length) ∧
        V.Recovers w.1.1 (S.table h200 w.1.2) (S.addresses h200 w.2)) * (2^128 * den) ≤
      (den + 2^128 * (ε_labels + ε_reads)) * (product (product zs secrets) coins).length + κ * (2^128 * den) := by
  refine Nat.le_trans (Nat.mul_le_mul_right _ (hits.mono _ ?_))
    (headline V S h200 session zs unique secrets coins shaped d fits count ε_labels ε_reads den labels reads κ succeeds)
  intro w ⟨ok,⟨e,seen,large⟩,keeps⟩
  exact ⟨ok,⟨_,by rw [seen]; exact counted_certifies h200 rfl (by decide) (by decide) (by decide +kernel) e,large⟩,keeps⟩

-- The list's parameters counted would bound little: 1,671 of 2,048 bits before the egress.
#guard threshold listed = 1671

-- The finder: nothing on the honest run; on a run whose prover relays another record, signed by a checksum
-- anyone can compute, that record.
def altered : Message := Record.message ⟨false, 100, [(100, 104), (110, 119), (120, 122)], []⟩
def forger : Strategy := fun h => (honest Toy.params h).map fun m =>
  if h.length = 5 then altered else if h.length = 6 then Toy.scheme.sign Toy.key Toy.session altered else m

#guard (findBreak (honest Toy.params) Toy.scheme Toy.params Toy.attesters Toy.session).isNone
#guard verdict Toy.scheme Toy.params forger PROVER Toy.attesters Toy.session = some [true]
#guard (findBreak forger Toy.scheme Toy.params Toy.attesters Toy.session).map (·.message) = some altered

-- The server as a prover, at the toy parameters: one that holds the fill whole is accepted.
def whole : Device Unit (List Message) := ⟨fun _ L => L, fun _ => 0, fun L _ i => L.getD i [], fun _ _ => ()⟩

#guard verdict Toy.scheme Toy.params (whole.strategy Toy.params ()) PROVER Toy.attesters Toy.session = some [true]

end Constructions.Wipe
