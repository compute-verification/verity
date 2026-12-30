import Proofs.Constructions.FlockTyped.MaskedFrontLaw
import Proofs.Constructions.FlockTyped.InnerLaw
import Proofs.Constructions.FlockTyped.SessionLaw
import Proofs.Constructions.FlockTyped.OpeningHiddenMasked
import Proofs.Constructions.FlockTyped.OpeningHiddenHolds
import constructions.FlockTyped.MaskedRepetition

/-! The masked repetition's law, at a field of characteristic 2: where the honest prover answers, its repetition passes
`checkMaskedRepetition` at the hidden commitment's cap; and it answers at coins that are not degenerate with β not
zero. -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity

variable {F : Type} [Field F] [Extension F] {Digest : Type} {S : Constraints}

omit [Extension F] in
/-- The slot-by-slot evaluation of the masked opening's messages is their evaluation at the pads. -/
theorem HiddenResponse.over_eval (h : Fin (padCount S) → F) (r : HiddenResponse Digest F (Affine F (padCount S))) :
    r.over (S := S) (fun _ a => a.eval h) (Affine.eval · h) = r.eval h := by
  have lane : ∀ j (s : Said (Affine F (padCount S))),
      laneOver (S := S) (fun _ a => a.eval h) (Affine.eval · h) j s = Said.eval s h := fun j s => by
    by_cases l : j < firstLanes S.m <;> simp [laneOver, l, Wide.map, Said.eval, Wide.eval]
  simp only [HiddenResponse.over, HiddenResponse.eval, lane]
  congr 1
  exact List.ext_getElem (by simp) (by simp)

variable [CharP F 2] [DecidableEq F] (lagrange : F → Fin 64 → F) (skip : SkipDomain F) (pinned : Fin 7 → F)
  (facts : ∀ z, SkipFacts lagrange skip.nodes z (skip.vanishing z) (skip.other z)) (fixed : ∀ i, pinned i ≠ 1)
  (packing : Packing F) (pf : PackingFacts packing) (ω : ℕ → F) (padding : F) [Inhabited Digest] [DecidableEq Digest]
  (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest) (tauLeaf : Word → List Bool → Digest)
  (saltBits : ℕ) (point : ℕ → F) (low : F → ℕ)

omit [Extension F] [CharP F 2] [DecidableEq Digest] in
/-- The inner argument answers only where its row holds and β is not zero, and its answer is `innerResponse`'s. -/
theorem innerProof_eq_some {node : Digest → Digest → Digest} {leaf : List Word → List Bool → Digest}
    {tauLeaf : Word → List Bool → Digest} {unpack : F → Word} {point : ℕ → F} {low : F → ℕ} {p : Pads F (padCount S)}
    {c : F} {rows : List (Equation (Affine F (padCount S)))} {coins : InnerCoins F}
    {a : InnerOpenings F Digest × InnerResponse F Digest}
    (e : innerProof (S := S) node leaf tauLeaf unpack point low p c rows coins = some a) :
    innerFails p rows coins = false ∧ coins.β ≠ 0 ∧ innerResponse node leaf tauLeaf unpack point low p c rows coins = a := by
  unfold innerProof at e
  split at e
  · cases e
  · next ok =>
    simp only [Bool.or_eq_true, decide_eq_true_eq, not_or, Bool.not_eq_true] at ok
    exact ⟨ok.1, ok.2, Option.some.inj e⟩

omit [Extension F] [CharP F 2] [DecidableEq Digest] in
/-- The inner argument answers only where β is not zero, and sends the repeated c with its pad. -/
theorem innerProof_some {node : Digest → Digest → Digest} {leaf : List Word → List Bool → Digest}
    {tauLeaf : Word → List Bool → Digest} {unpack : F → Word} {point : ℕ → F} {low : F → ℕ} {p : Pads F (padCount S)}
    {c : F} {rows : List (Equation (Affine F (padCount S)))} {coins : InnerCoins F}
    {a : InnerOpenings F Digest × InnerResponse F Digest}
    (e : innerProof (S := S) node leaf tauLeaf unpack point low p c rows coins = some a) :
    coins.β ≠ 0 ∧ a.2.c = c + p.h (Slot.c : Slot S).index := by
  obtain ⟨-, hβ, rfl⟩ := innerProof_eq_some e
  exact ⟨hβ, rfl⟩

include facts fixed pf in
/-- **The masked repetition's law, with its answer**: on a satisfying table, coins of the deployed lengths that are not
    degenerate, β not zero, and a tape that holds the salts, the honest masked repetition answers, and its check on the
    answer, at the hidden commitment's cap, gives equations that hold and a true bit. -/
theorem maskedRepetition_answers
    (w : Witness S) (bl : Blinds F) (rep : ℕ) (hrep : rep < 2) (points : LinkPoints F S) (drawn : Pads F (padCount S))
    (c : MaskedCoins F S) (hz : Satisfies S w.table) (h1 : 25 ≤ S.m) (h2 : S.m ≤ 35)
    (hfit : c.plain.opening.FitAt (hiddenSchedule S.m) S) (hbatch : c.inner.batch.length = 10)
    (hcolumns : c.inner.columns.length = innerQueries) (hs : w.Salted saltBits) (hd : c.degenerate = false)
    (hβ : c.inner.β ≠ 0) :
    ∃ o m, maskedRepetition lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S w bl rep
        (link S points) drawn c = some (o, m) ∧
      let v := checkMaskedRepetition lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S rep
        (hiddenCommitment ω padding node leaf saltBits packing.pack packing.bit S w bl) (link S points) m c o
      Hold v.1 ∧ v.2 = true := by
  have hd' := hd
  simp only [MaskedCoins.degenerate, Bool.or_eq_false_iff, List.any_eq_false, List.mem_finRange, decide_eq_true_eq,
    forall_true_left, Bool.not_eq_false'] at hd'
  obtain ⟨hout, hpair⟩ := hd'
  simp only [maskedRepetition, maskedRepetitionResponse, MaskedCoins.stops, hd, Bool.false_or]
  obtain ⟨z₁, z₂, z₃⟩ := zerocheck_phase_correct lagrange skip pinned facts fixed S w.table c.plain.zerocheck hz hout
  set z := zerocheck lagrange skip pinned S w.table c.plain.zerocheck with hzdef
  obtain ⟨l₁, l₂, l₃⟩ := lincheck_phase_correct lagrange S w.table z.1 c.plain.lincheck hz z₃
  set l := lincheck lagrange S w.table z.1 c.plain.lincheck with hldef
  have hcs : ∀ i, (gather l.1 (z.1.cClaim lagrange) (link S points) i).Holds w.table := fun i => by
    unfold gather
    split_ifs
    · exact l₃
    · exact z₃.2.2
    · exact link_correct S w.table points _ hz
  obtain ⟨s₁, s₂, s₃⟩ := ringSwitch_correct packing pf S w.table _ c.plain.ringSwitch hcs
  set s := ringSwitch packing S w.table (gather l.1 (z.1.cClaim lagrange) (link S points)) c.plain.ringSwitch with hsdef
  obtain ⟨oh, oe, ob⟩ := hidden_holds ω padding node leaf saltBits low packing.pack
    packing.bit S w bl rep s.1 c.opening h1 h2 hfit hpair hrep hs pf.pack_bit s₃
  set r := hiddenOpening ω padding node leaf low saltBits packing.pack packing.bit S w bl rep s.1 c.opening
  clear_value r
  have hlift : (fun i => (link S points i).lift) = link S points := funext fun i => by
    simp only [Claim.lift, Sent.zero, zero_add]
  set p : Pads F (padCount S) := { drawn with h := closePads S drawn.h } with hp
  set m : MaskedMessages Digest F F S := ⟨z.2, l.2, s.2, r.2⟩ with hm
  have front := maskedFront_correct lagrange skip pinned packing (link S points) drawn.h m c.plain
  simp only [hm, hlift, z₁, l₁, s₁] at front
  set cap := hiddenCommitment ω padding node leaf saltBits packing.pack packing.bit S w bl
  set c' := z.1.c + p.h (Slot.c : Slot S).index with hc'
  set fr := maskedFront lagrange skip pinned packing S (link S points) (cover p.h m) c' c.plain with hfr
  obtain ⟨f₁, f₂, f₃, f₄⟩ := front
  have rowsHold := f₄ z₂ l₂ s₂
  have eval := masked_checkHidden p.h ω packing.pack low padding node leaf saltBits S rep cap fr.1
    (read (cover p.h m)).opening c.opening r.1
  have bEq : (⟨fr.1.total.eval p.h, fr.1.basis⟩ : Batched F F S) = s.1 := by
    rw [show fr.1.total.eval p.h = s.1.total from f₁, show fr.1.basis = s.1.basis from f₂]
  have rEq : (read (cover p.h m)).opening.eval p.h = r.2 := by
    rw [← HiddenResponse.over_eval]
    exact congrArg MaskedMessages.opening (eval_read_cover p.h m)
  rw [bEq, rEq] at eval
  obtain ⟨e₁, e₂⟩ := eval
  set v := checkHidden ω packing.pack low padding node leaf saltBits S rep cap fr.1 (read (cover p.h m)).opening
    c.opening r.1 with hv
  have all : ∀ e ∈ fr.2.2 ++ v.1, e.1.eval p.h = e.2.eval p.h := fun e he => by
    rcases List.mem_append.mp he with he | he
    · exact rowsHold e he
    · exact oh _ (e₁ ▸ List.mem_map_of_mem (f := fun e : Equation (Affine F (padCount S)) => (e.1.eval p.h, e.2.eval p.h)) he)
  obtain ⟨oi, ri, i₁, i₂, i₃⟩ := inner_correct node leaf tauLeaf packing.bit point low drawn.h p rfl z.1.c
    (fr.2.2 ++ v.1) all c.inner (by rw [hbatch]; rfl) hcolumns hβ
  have riC : ri.c = c' := (innerProof_some i₁).2
  refine ⟨⟨r.1, oi⟩, ⟨padsRoot node leaf packing.bit point p, cover p.h m, ri⟩, ?_, ?_⟩
  · have hand : v.1 = handOver (laneClaim fr.1.total (read (cover p.h m)).opening c.plain.opening)
        (read (cover p.h m)).opening.handOver c.pair := rfl
    rw [hand] at i₁
    obtain ⟨hf, -, hr⟩ := innerProof_eq_some i₁
    simp only [decide_eq_false hβ]
    split
    · next h =>
      rw [Bool.false_or] at h
      exact absurd (hf.symm.trans h) Bool.false_ne_true
    · exact congrArg (fun x : InnerOpenings F Digest × InnerResponse F Digest =>
        some ((⟨r.1, x.1⟩ : MaskedOpenings Digest F),
          (⟨padsRoot node leaf packing.bit point p, cover p.h m, x.2⟩ : MaskedResponse Digest F S))) hr
  · simp only [checkMaskedRepetition, riC]
    refine ⟨fun e he => ?_, ?_⟩
    · rcases List.mem_append.mp he with he | he
      · rcases List.mem_append.mp he with he | he
        · exact s₂ e (List.mem_of_mem_drop (f₃ ▸ he))
        · exact oe e (congrArg Prod.fst e₂ ▸ he)
      · exact i₂ e he
    · exact Bool.and_eq_true_iff.mpr ⟨(congrArg Prod.snd e₂).trans ob, i₃⟩

omit [CharP F 2] [DecidableEq Digest] in
/-- The masked repetition answers only at coins that are not degenerate, β not zero. -/
theorem maskedRepetition_some {w : Witness S} {bl : Blinds F} {rep : ℕ} {links : Fin (2 * S.regions.length) → Claim F F S}
    {drawn : Pads F (padCount S)} {c : MaskedCoins F S} {a : MaskedOpenings Digest F × MaskedResponse Digest F S}
    (e : maskedRepetition lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S w bl rep links
      drawn c = some a) : c.degenerate = false ∧ c.inner.β ≠ 0 := by
  unfold maskedRepetition at e
  dsimp only at e
  split at e
  · cases e
  · next hd =>
    simp only [MaskedCoins.stops, Bool.or_eq_true, decide_eq_true_eq, not_or, Bool.not_eq_true] at hd
    exact ⟨hd.1.1, hd.1.2⟩

end Constructions.FlockTyped
