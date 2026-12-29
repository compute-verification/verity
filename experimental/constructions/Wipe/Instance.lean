import constructions.Wipe.Headline

/-! The wipe at the parameters of record, by evaluation: what an accept publishes, counted or not. The
    counted wipe is the same protocol at `counted := true` (`Toy.counted` runs it in `Honest.lean`). -/
set_option autoImplicit false
namespace Constructions.Wipe
open Verity Rounds Rounds.Execution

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
    3.2% of its 1.2 terabits): the runs accepted with no forgery that keep it are a share at most
    2^-128 + ε_labels + ε_reads. -/
theorem h200_point {Z K : Type} (V : Device Z K) (S : Scheme) (session : Message) (zs : List Z) (unique : zs.Nodup)
    (secrets coins : List Message) (shaped : S.Shaped h200 secrets coins) (d : (Z × Message) × Message → Attesters)
    (fits : V.Fits h200)
    (count : ∀ w ∈ product (product zs secrets) coins,
      V.sent (V.fill w.1.1 (S.table h200 w.1.2)) ≤ (d w).egress ∧ (d w).egress < 2^64)
    (ε_labels ε_reads : Rat) (labels : labelsAdvantage V S h200 zs secrets coins ≤ ε_labels)
    (reads : readsAdvantage V S h200 zs coins ≤ ε_reads) :
    share (product (product zs secrets) coins) (fun w =>
      let d := (d w).drawn w.1.2 w.2
      let σ := V.strategy h200 w.1.1
      verdict S h200 σ PROVER d session = some [true] ∧
        (∃ e, reported σ S h200 d session = some e ∧ 2^(39068035213 + e) ≤ zs.length) ∧
        ¬Forged σ S h200 d session ∧ V.Keeps w.1.1 (S.table h200 w.1.2) (S.addresses h200 w.2)) ≤
      1 / (2^128 : Nat) + ε_labels + ε_reads := by
  refine Rat.le_trans (share_mono _ ?_)
    (headline V S h200 session zs unique secrets coins shaped d fits count ε_labels ε_reads labels reads)
  intro w _ ⟨ok,⟨e,seen,large⟩,honest,keeps⟩
  exact ⟨ok,⟨_,by rw [seen]; exact counted_certifies h200 rfl (by decide) (by decide) (by decide +kernel) e,large⟩,honest,keeps⟩

-- The list's parameters counted would bound little: 1,671 of 2,048 bits before the egress.
#guard threshold listed = 1671

-- The server a strategy is, at the toy parameters: one that holds the fill whole is accepted.
def whole : Device Unit (List Message) := ⟨fun _ L => L, fun _ => 0, fun L _ i => L.getD i [], fun _ _ => ()⟩

#guard verdict Toy.scheme Toy.params (whole.strategy Toy.params ()) PROVER Toy.attesters Toy.session = some [true]

end Constructions.Wipe
