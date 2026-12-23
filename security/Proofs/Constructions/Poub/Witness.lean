import Proofs.Constructions.Poub.AcceptLog
import Proofs.Constructions.Poub.Complete

/-!
# PoUB (P2): the premises hold together

`premises_hold`: every premise `present_bound` takes, of the run and of the sketch model, holds at once with an accepted
outcome, on `Accept.Presentable` alone. It is a witness that the premises don't exclude each other, no useful prover:

* the run: the log of `accepted_case` at the coins it was released, over a store of two zero units, and none at any other;
* the device: chips that hold the store and tag both units, and a key that is the outcome's own, so `SketchHashRandom` holds
  at any error. The deployed key is a fixed function's, for which that premise is false at a small error: it is the
  random-oracle model's;
* the rank tail: `ε = 1`, so the bound there is over 1. `SketchRank` at `2^-95.2491` is evaluated outside Lean.

`Presentable` is open: the check reads a root's and a window's openings line by `Lean.Json.parse`, whose functions are
`partial`, so the kernel holds them opaque and no proof can say what any line parses to. Every other step of the accept is
proved.
-/

set_option autoImplicit false

namespace Verity.Constructions.Poub

open _root_.Poub ResourceAccounting.RateSketch ResourceAccounting.Remote.Sketch ResourceAccounting.Remote.Sketch.Assumptions
  ResourceAccounting.Assumptions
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

/-- **One accepted honest case, over a store of two units**: the check accepts it, its closing coins are whole and one a
window, its lines are decoded, and it holds no break of the store's root. -/
def AcceptedCase : Prop :=
  ∃ (D : Data 2 257 0 Sector) (p : P2Protocol.Params) (plan : Plan) (b : ByteArray) (e : P2Protocol.Evidence)
    (coins : Fin 6 → ByteArray), Accepted p (commitment plan b D) (storeOf (fun _ => .empty) D) e ∧
      (∀ t, (coins t).size = Session.sampleBytes 1024 1) ∧ (∀ (t : Fin 6) coin, Released e t coin → coin = coins t) ∧
      Decoded e.log

/-- **There is one**, if the check's JSON reader can present its lines. The store is zero, so its blocks are one and no
opening of it can break its root. -/
theorem accepted_case (h : Accept.Presentable) : AcceptedCase := by
  let D : Data 2 257 0 Sector := fun _ _ => 0
  let blocks := storeOf (fun _ => .empty) D
  have hsz : ∀ j < 8, (blocks j).size = P2.BLOCK_BYTES := fun j hj => by
    show (storeOf _ _ _).size = _
    unfold storeOf
    rw [dite_eq_left (by omega : j / 4 < 2)]
    simp [← ByteArray.size_data]
  have hone : ∀ i < 8, ∀ j < 8, blocks i = blocks j := fun i hi j hj => by
    show storeOf _ _ _ = storeOf _ _ _
    unfold storeOf
    rw [dite_eq_left (by omega : i / 4 < 2), dite_eq_left (by omega : j / 4 < 2)]
    refine ByteArray.ext (Array.ext (by simp) fun x _ _ => ?_)
    simp only [Array.getElem_map]
    split <;> split <;> rfl
  have hst := stored_eight hsz
  obtain ⟨p, e, hv, hd, hf⟩ := Accept.accept_ok (blocks := blocks) (held := (commitment Accept.plan .empty D).held)
    (b := .empty) h rfl
    (by simp [commitment, registration, P2.Registration.units, P2.Registration.blocks, P2.UNIT_BLOCKS]) rfl (fun j hj => hst j (by show j < 8; omega)) (Properties.Poub.zeros_size _) Accept.sample_four
  refine ⟨D, p, Accept.plan, .empty, e, fun _ => zeros (Session.sampleBytes 1024 1), ⟨hv, ?_⟩, fun _ => Properties.Poub.zeros_size _,
    fun t coin ⟨now, l, hl, hop⟩ => ?_, hd⟩
  · rintro ⟨t, os, ⟨line, v, ⟨l, hl, hop⟩, hm, rfl⟩, o, ho, j, b, hb, hc, hne, -⟩
    have := hf l hl
    rw [hop] at this
    have hb : b < 4 := hb
    exact hne ((this v hm o ho b hb).trans (hone b (by omega) j (lt_blocks hc)))
  · have := hf l hl
    rw [hop] at this
    exact Option.some.inj this

/-- The log of no request is accepted. -/
theorem not_accepted_empty {p : P2Protocol.Params} {c : P2Protocol.Commitment} {blocks : Nat → ByteArray}
    {close : P2Protocol.SignedClose} : ¬ Accepted p c blocks ⟨#[], close⟩ := by
  rintro ⟨⟨out, prof, h⟩, -⟩
  obtain ⟨s, -, -, -, -, -, haud, -⟩ := relation_of_accept h
  obtain ⟨-, coin, ds, os, ⟨now, l, hl, -⟩, -⟩ := haud 0 (by omega)
  simp at hl

/-! ## The device -/

/-- Both units on chip, each tagged by one query. -/
def device : ResourceAccounting.RateSketch.Prover 2 257 0 512 131584 0 2 256 Sector (SketchSigns 16 257) (Fin 16 → ZMod (2 ^ 32)) where
  held := Finset.univ
  held_le := by simp
  chip σ v := .tag (Fin.elim0, 0, ResourceAccounting.RateSketch.sketch σ fun u => v ⟨(0, u), Finset.mem_univ _⟩) fun y =>
    .tag (Fin.elim0, 1, ResourceAccounting.RateSketch.sketch σ fun u => v ⟨(1, u), Finset.mem_univ _⟩) fun z => .done fun i => if i = 0 then y else z
  bounded σ v O D := by simp [Chip.linkSteps, Chip.queries]

/-- The keys of six windows of `K` passes, one candidate a pass: what the witness reads SHA-512's outputs over. -/
abbrev KeysOf (K : ℕ) : Type := Keys (6 * K) 2 257 512 16 fun _ => 1

/-- The device in every pass, at the outcome's own keys. -/
def honestRun (κ K : ℕ) : ResourceAccounting.Remote.Sketch.Run (Unit × (Fin 6 → Pous.Bits κ)) (KeysOf K) (6 * K) 2 257 512
    131584 0 2 16 fun _ => 1 where
  device _ _ _ _ := device
  keys _ _ x := x
  kept _ _ := 0

/-- Finitely many reals have a bound. -/
theorem exists_bound {α : Type} [Finite α] (f : α → ℝ) : ∃ b, ∀ a, f a ≤ b :=
  ((Set.finite_range f).bddAbove).imp fun _ h a => h ⟨a, rfl⟩

theorem pr_le {α : Type} [Fintype α] (P : α → Prop) : Pous.pr P ≤ 1 := by
  classical
  rw [Pous.pr_def]
  exact ENNReal.div_le_of_le_mul (by rw [one_mul]; exact_mod_cast Finset.card_le_univ _)

/-- **Every premise of `present_bound` holds at once, with an accepted outcome**, if the check's JSON reader can present its
lines. In `present_bound`'s order: of the store, the run, the challenger, the binding term, the passes, and the sketch model. -/
theorem premises_hold (h : Accept.Presentable) : ∃ (κ K : ℕ) (p : Data 2 257 0 Sector → P2Protocol.Params)
    (c : Data 2 257 0 Sector → P2Protocol.Commitment) (tail : Data 2 257 0 Sector → ℕ → ByteArray)
    (A : Joint Unit (KeysOf K) κ 2 → P2Protocol.Evidence) (Ch : Joint Unit (KeysOf K) κ 2 → Closes)
    (M : Memory (Joint Unit (KeysOf K) κ 2) 2) (bind : ℝ) (Q : ℕ),
    (∀ D, Stored (c D).held.reg (storeOf (tail D) D)) ∧ (∀ D, (c D).held.reg.units = 2) ∧
    (∀ D, LiveRun (p D) (c D) (storeOf (tail D) D) (atStore A D)) ∧ (∀ ω, Decoded (A ω).log) ∧
    (∀ D, Faithful (atStore Ch D) coinsAt) ∧ BindingBelow p c tail A bind ∧
    (∀ ω, (trace p c tail A K M).accepts ω → ∀ s, P2Protocol.replay (p ω.2.1) (c ω.2.1) (A ω) = .ok s →
      ∀ t < 6, (lengths s t).size ≤ K) ∧
    SketchRank 16 257 12 (ENNReal.ofReal 1) ∧ ∑ _j : Fin (6 * K), 1 ≤ Q + 6 * K ∧ ∑ _j : Fin (6 * K), 2 ≤ Q ∧
    SketchHashRandom (honestRun κ K) (((Q : ℝ) + (6 * K : ℕ)) ^ 2 / 2 ^ 257) ∧ KeyBudget (honestRun κ K) (fun _ => 2) ∧
    Receipted (honestRun κ K) (trace p c tail A K M) ∧ Present (honestRun κ K) (trace p c tail A K M) ∧
    ∃ ω, (trace p c tail A K M).accepts ω := by
  classical
  obtain ⟨D₀, p, plan, b, e, coins, hacc, hsz, hrel, hdec⟩ := accepted_case h
  have hx := fun t => coin_onto (κ := 8 * Session.sampleBytes 1024 1) (b := coins t) (by rw [hsz t]; omega)
  choose w hw using hx
  obtain ⟨⟨out, prof, hv⟩, -⟩ := id hacc
  obtain ⟨s₀, -, -, hs₀, -⟩ := relation_of_accept hv
  obtain ⟨K, hK⟩ : ∃ K, K = ∑ t ∈ Finset.range 6, (lengths s₀ t).size := ⟨_, rfl⟩
  let A : Joint Unit (KeysOf K) (8 * Session.sampleBytes 1024 1) 2 → P2Protocol.Evidence :=
    fun ω => if ω.1.2 = w ∧ ω.2.1 = D₀ then e else ⟨#[], e.close⟩
  let c := commitment plan b
  let Ch : Joint Unit (KeysOf K) (8 * Session.sampleBytes 1024 1) 2 → Closes :=
    fun ω _ => if ω.1.2 = w ∧ ω.2.1 = D₀ then [(P2Protocol.headOf p (c D₀), e.log)] else []
  let M : Memory (Joint Unit (KeysOf K) (8 * Session.sampleBytes 1024 1) 2) 2 := ⟨fun _ j => j, fun _ _ => Finset.univ, fun _ _ => ∅⟩
  have key : ∀ {q : P2Protocol.Params} {c' : P2Protocol.Commitment} {bl : ℕ → ByteArray}
      {ω : Joint Unit (KeysOf K) (8 * Session.sampleBytes 1024 1) 2}, Accepted q c' bl (A ω) →
      A ω = e ∧ ω.1.2 = w ∧ ω.2.1 = D₀ := by
    intro q c' bl ω ha
    by_cases hc : ω.1.2 = w ∧ ω.2.1 = D₀
    · exact ⟨ite_eq_left hc, hc⟩
    · have : A ω = ⟨#[], e.close⟩ := ite_eq_right hc
      rw [this] at ha; exact (not_accepted_empty ha).elim
  let bindAt := fun D => ((receipts p (c D) (atStore A D)).binding
    (ResourceAccounting.SecurityProofs.Remote.RawSample.openings (runAt (fun _ => p) c (fun _ _ => .empty) A D))).toReal
  obtain ⟨bind, hbind⟩ := exists_bound bindAt
  have every : ∀ ω j (d : Fin 1) (t : Fin 2), t ∈ (honestRun (8 * Session.sampleBytes 1024 1) K).correctAt ω j d := by
    intro ω j d t
    simp only [Run.correctAt, Run.devAt, Run.coins, Prover.correct, Prover.tags, Prover.prog, honestRun, device, Chip.run,
      Finset.mem_filter, Finset.mem_univ, true_and]
    fin_cases t <;> simp <;> exact congrArg _ (Prod.ext (Subsingleton.elim _ _) rfl)
  refine ⟨_, K, fun _ => p, c, fun _ _ => .empty, A, Ch, M, bind, 12 * K, fun D => ?_,
    fun D => ?_, fun D t ω ω' _ _ ha ha' s s' hs hs' => ?_, fun ω => ?_, fun D ω pk x hx => ?_, fun D => ?_,
    fun ω ha s hs t ht => ?_, ?_, by simp, by simp; omega, fun _ _ _ => le_self_add, fun _ _ _ _ _ => ?_,
    fun ω _ j b _ => ⟨b, every ω j _ b, rfl⟩, fun ω _ j _ _ b _ => ⟨j, le_rfl, Nat.lt_succ_self _, ?_⟩,
    (((), w), D₀, fun _ _ => (0, fun _ => 0)), ?_⟩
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
  · by_cases hc : ω.1.2 = w ∧ ω.2.1 = D₀
    · rw [show A ω = e from ite_eq_left hc]; exact hdec
    · rw [show A ω = ⟨#[], e.close⟩ from ite_eq_right hc]; intro l hl; simp at hl
  · by_cases hc : ω.2 = w ∧ D = D₀
    · obtain rfl : x = _ := List.mem_singleton.1 (by simpa [Ch, atStore, hc] using hx)
      refine ⟨hdec, fun t now coin hl => ?_⟩
      rw [hrel t coin ⟨now, hl⟩, ← hw t, coinsAt, hc.1]
    · simp [Ch, atStore, hc] at hx
  · exact hbind D
  · obtain ⟨he, -, hD⟩ := key ha
    rw [he, hD] at hs
    cases hs.symm.trans hs₀
    rw [hK]
    exact Finset.single_le_sum (f := fun t => (lengths s₀ t).size) (fun _ _ => Nat.zero_le _) (Finset.mem_range.2 ht)
  · rw [ENNReal.ofReal_one]; exact pr_le _
  · simp [honestRun, device, Prover.prog, Chip.queries]
  · exact Finset.mem_union_left _ (Finset.mem_univ _)
  · show Accepted p (c D₀) _ (A (((), w), D₀, _))
    rw [show A (((), w), D₀, _) = e from ite_eq_left ⟨rfl, rfl⟩]
    exact hacc

end Verity.Constructions.Poub
