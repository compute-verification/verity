import Proofs.Constructions.Poub.Complete

/-!
# PoUB (P2): the run premises of `present_bound` hold together

`premises_hold`: from one accepted honest case over a store of two units (`AcceptedCase`), a strategy that meets every
premise `present_bound` puts on the run, at every store, and is accepted at some outcome. So those premises are not
vacuous if the check accepts anything of that shape.

`AcceptedCase` is what `Complete.lean`'s `#guard` evaluates, and it is **not provable of the check as it is written**. The
check reads every root and openings line by Lean's JSON parser (`P2Session.messageOf`, `Lean.Json.parse`), whose recursive
functions (`Lean.Json.Parser.anyCore`, `objectCore`, `arrayCore`, `strCore`) are `partial`: the kernel holds them as opaque
constants, so no proof can say what any line parses to, by evaluation or otherwise. A total parser in the check would leave
only the cost of the example's SHA-512 calls. The theorems that read an accept are untouched: they take what the parser
returned as given.

Of the model's premises, an honest device meets by construction: `KeyBudget`, at `qtot` the hashes it makes; `Receipted`,
as its receipts are the sketches' hashes at the pass's seed; `Present`, if every sector it obtains is of a unit it holds in
memory or on a chip in the pass. `SketchRank` is a statement about uniform signs, which no device affects.
`SketchHashRandom` is about SHA-512 and holds of no device by construction. Nothing here proves these of a device.
-/

set_option autoImplicit false

namespace Verity.Constructions.Poub

open _root_.Poub ResourceAccounting.RateSketch
open Honest (registration)

/-- Every coin's bytes are some uniform coin's. -/
theorem coin_onto {κ : ℕ} {b : ByteArray} (h : b.size = κ / 8) : ∃ x : Pous.Bits κ,
    Properties.Spot.bytesOf (ResourceAccounting.SecurityProofs.Remote.RawSample.coinBytes x) = b := by
  let src : Fin (κ / 8) → Fin 256 := fun i => (b.data[i]'(by have := i.isLt; have : b.data.size = b.size := rfl; omega)).toFin
  let f := (ResourceAccounting.SecurityProofs.Remote.RawSample.bytesEquiv (κ / 8)).symm src
  refine ⟨Function.extend ResourceAccounting.SecurityProofs.Remote.RawSample.byteBit f fun _ => false, ?_⟩
  have hf : ResourceAccounting.SecurityProofs.Remote.RawSample.coinBytes
      (Function.extend ResourceAccounting.SecurityProofs.Remote.RawSample.byteBit f fun _ => false) = src := by
    unfold ResourceAccounting.SecurityProofs.Remote.RawSample.coinBytes
    simp only [ResourceAccounting.SecurityProofs.Remote.RawSample.byteBit_injective.extend_apply]
    exact Equiv.apply_symm_apply _ _
  rw [hf]
  refine ByteArray.ext (Array.ext (by simp [Properties.Spot.bytesOf, ← h]) fun i h1 h2 => ?_)
  simp [Properties.Spot.bytesOf, src]

open PousVerifier.Merkle in
/-- Over eight leaves, each one's path checks. -/
theorem path_eight (ls : Array ByteArray) (h8 : ls.size = 8) (h : ∀ j < 8, ls[j]!.size = 64) :
    ∀ j < 8, verifyPath (mth ls 0 8) 8 j ls[j]! (path ls j) = true := by
  have hn : ∀ a b, (node a b).size = 64 := fun a b => Flock.Sha512.hash_size _
  have s2 : split 2 = 1 := by decide +kernel
  have s4 : split 4 = 2 := by decide +kernel
  have s8 : split 8 = 4 := by decide +kernel
  have m1 : ∀ i < 8, mth ls i 1 = ls[i]! := fun i hi => by
    rw [mth]; simp [h8, hi]
  have m2 : ∀ i, mth ls i 2 = node (mth ls i 1) (mth ls (i + 1) 1) := fun i => by rw [mth]; simp [s2]
  have m4 : ∀ i, mth ls i 4 = node (mth ls i 2) (mth ls (i + 2) 2) := fun i => by rw [mth]; simp [s4]
  have m8 : mth ls 0 8 = node (mth ls 0 4) (mth ls 4 4) := by rw [mth]; simp [s8]
  have p1 : ∀ lo i, pathFrom ls lo 1 i = #[] := fun lo i => by rw [pathFrom]; simp
  have p2 : ∀ lo i, pathFrom ls lo 2 i = if i < 1 then (pathFrom ls lo 1 i).push (mth ls (lo + 1) 1)
      else (pathFrom ls (lo + 1) 1 (i - 1)).push (mth ls lo 1) := fun lo i => by rw [pathFrom]; simp [s2]
  have p4 : ∀ lo i, pathFrom ls lo 4 i = if i < 2 then (pathFrom ls lo 2 i).push (mth ls (lo + 2) 2)
      else (pathFrom ls (lo + 2) 2 (i - 2)).push (mth ls lo 2) := fun lo i => by rw [pathFrom]; simp [s4]
  have p8 : ∀ i, pathFrom ls 0 8 i = if i < 4 then (pathFrom ls 0 4 i).push (mth ls 4 4)
      else (pathFrom ls 4 4 (i - 4)).push (mth ls 0 4) := fun i => by rw [pathFrom]; simp [s8]
  intro j hj
  unfold path
  rw [h8, m8]
  interval_cases j <;>
    simp [p8, p4, p2, p1, m4, m2, m1, verifyPath, Id.run, DIGEST, hn, h] <;> rfl

/-- The eight-block registration's store. -/
theorem stored_eight {blocks : Nat → ByteArray} (h : ∀ j < 8, (blocks j).size = P2.BLOCK_BYTES) :
    Stored (registration blocks) blocks := by
  intro j hj
  have hj : j < 8 := hj
  have hl : ∀ i < 8, (Honest.leaves blocks)[i]! =
      PousVerifier.Merkle.packageLeaf (zeros P2.POUS_SALT_BYTES) (i / 4) (i % 4) (blocks i) := fun i hi => by
    rw [getElem!_pos _ i (by simpa [Honest.leaves] using hi)]; simp [Honest.leaves]
  refine ⟨PousVerifier.Merkle.path (Honest.leaves blocks) j, ?_⟩
  unfold P2.Registration.checkPath
  rw [Bool.and_eq_true]
  refine ⟨by simpa using h j hj, ?_⟩
  have := path_eight (Honest.leaves blocks) (by simp [Honest.leaves])
    (fun i hi => by rw [hl i hi]; exact Flock.Sha512.hash_size _) j hj
  rw [hl j hj] at this
  exact this

/-- The commitment to the store `D` of two units, at a plan. -/
def commitment (plan : Plan) (b : ByteArray) (D : Data 2 257 0 Sector) : P2Protocol.Commitment :=
  ⟨⟨registration (storeOf (fun _ => .empty) D), plan⟩, b⟩

/-- **One accepted honest case, over a store of two units** (evaluated, not provable: module docstring): the check accepts
it, its closing coins are whole and one a window, its lines are decoded, and it holds no break of the store's root. -/
def AcceptedCase : Prop :=
  ∃ (D : Data 2 257 0 Sector) (p : P2Protocol.Params) (plan : Plan) (b : ByteArray) (e : P2Protocol.Evidence)
    (coins : Fin 6 → ByteArray), Accepted p (commitment plan b D) (storeOf (fun _ => .empty) D) e ∧
      (∀ t, (coins t).size = Session.sampleBytes 1024 1) ∧ (∀ (t : Fin 6) coin, Released e t coin → coin = coins t) ∧
      Decoded e.log

/-- The log of no request is accepted. -/
theorem not_accepted_empty {p : P2Protocol.Params} {c : P2Protocol.Commitment} {blocks : Nat → ByteArray}
    {close : P2Protocol.SignedClose} : ¬ Accepted p c blocks ⟨#[], close⟩ := by
  rintro ⟨⟨out, prof, h⟩, -⟩
  obtain ⟨s, -, -, -, -, -, haud, -⟩ := relation_of_accept h
  obtain ⟨-, coin, ds, os, ⟨now, l, hl, -⟩, -⟩ := haud 0 (by omega)
  simp at hl

/-- **The run premises hold together**, with an accepted outcome, from one accepted case: the prover that leaves that
case's log at the coins it was released, and an empty one at every other. It is no efficient or useful prover, only a
witness that the premises don't exclude each other: `Stored`, the store's count, `LiveRun`, the passes' bound, and a
challenger that signed that case's close alone and is `Faithful`, each at every store, and `Decoded`. -/
theorem premises_hold (h : AcceptedCase) : ∃ (κ K : ℕ) (p : Data 2 257 0 Sector → P2Protocol.Params)
    (c : Data 2 257 0 Sector → P2Protocol.Commitment) (tail : Data 2 257 0 Sector → ℕ → ByteArray)
    (A : Joint Unit Unit κ 2 → P2Protocol.Evidence) (Ch : Joint Unit Unit κ 2 → Closes),
    (∀ D, Stored (c D).held.reg (storeOf (tail D) D)) ∧ (∀ D, (c D).held.reg.units = 2) ∧
    (∀ D, LiveRun (p D) (c D) (storeOf (tail D) D) (atStore A D)) ∧
    (∀ D, Faithful (atStore Ch D) coinsAt) ∧ (∀ ω, Decoded (A ω).log) ∧
    (∀ ω, Accepted (p ω.2.1) (c ω.2.1) (storeOf (tail ω.2.1) ω.2.1) (A ω) → ∀ s,
      P2Protocol.replay (p ω.2.1) (c ω.2.1) (A ω) = .ok s → ∀ t < 6, (lengths s t).size ≤ K) ∧
    ∃ ω, Accepted (p ω.2.1) (c ω.2.1) (storeOf (tail ω.2.1) ω.2.1) (A ω) := by
  classical
  obtain ⟨D₀, p, plan, b, e, coins, hacc, hsz, hrel, hdec⟩ := h
  have hx := fun t => coin_onto (κ := 8 * Session.sampleBytes 1024 1) (b := coins t) (by rw [hsz t]; omega)
  choose w hw using hx
  let A : Joint Unit Unit (8 * Session.sampleBytes 1024 1) 2 → P2Protocol.Evidence :=
    fun ω => if ω.1.2 = w ∧ ω.2.1 = D₀ then e else ⟨#[], e.close⟩
  let c := commitment plan b
  let Ch : Joint Unit Unit (8 * Session.sampleBytes 1024 1) 2 → Closes :=
    fun ω _ => if ω.1.2 = w ∧ ω.2.1 = D₀ then [(P2Protocol.headOf p (c D₀), e.log)] else []
  have key : ∀ {q : P2Protocol.Params} {c' : P2Protocol.Commitment} {bl : ℕ → ByteArray}
      {ω : Joint Unit Unit (8 * Session.sampleBytes 1024 1) 2}, Accepted q c' bl (A ω) →
      A ω = e ∧ ω.1.2 = w ∧ ω.2.1 = D₀ := by
    intro q c' bl ω ha
    by_cases hc : ω.1.2 = w ∧ ω.2.1 = D₀
    · exact ⟨ite_eq_left hc, hc⟩
    · have : A ω = ⟨#[], e.close⟩ := ite_eq_right hc
      rw [this] at ha; exact (not_accepted_empty ha).elim
  obtain ⟨⟨out, prof, hv⟩, -⟩ := id hacc
  obtain ⟨s₀, -, -, hs₀, -⟩ := relation_of_accept hv
  refine ⟨_, ∑ t ∈ Finset.range 6, (lengths s₀ t).size, fun _ => p, c, fun _ _ => .empty, A, Ch, fun D => ?_,
    fun D => ?_, fun D t ω ω' _ _ ha ha' s s' hs hs' => ?_, fun D ω pk x hx => ?_, fun ω => ?_,
    fun ω ha s hs t ht => ?_, (((), w), D₀, ()), ?_⟩
  · refine stored_eight fun j hj => ?_
    have : j / 4 < 2 := by omega
    unfold storeOf
    rw [dite_eq_left this]
    simp [← ByteArray.size_data]
  · simp [c, commitment, registration, P2.Registration.units, P2.Registration.blocks, P2.UNIT_BLOCKS]
  · rw [show atStore A D ω = e from (key ha).1] at hs
    rw [show atStore A D ω' = e from (key ha').1] at hs'
    cases hs.symm.trans hs'
    exact ⟨rfl, rfl⟩
  · by_cases hc : ω.2 = w ∧ D = D₀
    · obtain rfl : x = _ := List.mem_singleton.1 (by simpa [Ch, atStore, hc] using hx)
      refine ⟨hdec, fun t now coin hl => ?_⟩
      rw [hrel t coin ⟨now, hl⟩, ← hw t, coinsAt, hc.1]
    · simp [Ch, atStore, hc] at hx
  · by_cases hc : ω.1.2 = w ∧ ω.2.1 = D₀
    · rw [show A ω = e from ite_eq_left hc]; exact hdec
    · rw [show A ω = ⟨#[], e.close⟩ from ite_eq_right hc]; intro l hl; simp at hl
  · obtain ⟨he, -, hD⟩ := key ha
    rw [he, hD] at hs
    cases hs.symm.trans hs₀
    exact Finset.single_le_sum (f := fun t => (lengths s₀ t).size) (fun _ _ => Nat.zero_le _) (Finset.mem_range.2 ht)
  · show Accepted p (c D₀) _ (A (((), w), D₀, ()))
    rw [show A (((), w), D₀, ()) = e from ite_eq_left ⟨rfl, rfl⟩]
    exact hacc

end Verity.Constructions.Poub
