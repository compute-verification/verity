module

public import Proofs.Constructions.FlockTyped.MaskedStartBound
public import Proofs.Constructions.FlockTyped.MaskedStartLaw
import security.Proofs.Finite

/-! The initial padding error for one repetition in the actual session. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Verity.Security Rounds Rounds.Execution Common FlockSoundness FlockSoundness.Model
open _root_.Flock (F128)

variable {Digest : Type} {S : Constraints}

def startBatch (points : LinkPoints F128 S) (h : Fin (padCount S) → F128)
    (u : MaskedMessages Digest F128 F128 S) (k : RepetitionCoins F128 S) :=
  let a := cover h u
  (checkFront lagrange skip pinned packing S (fun i => (link S points i).lift)
    a.zerocheck a.lincheck a.ringSwitch k).1

theorem startBatch_congr (points : LinkPoints F128 S) (h : Fin (padCount S) → F128)
    (u v : MaskedMessages Digest F128 F128 S) (k l : RepetitionCoins F128 S)
    (sent : (u.zerocheck, u.lincheck, u.ringSwitch) = (v.zerocheck, v.lincheck, v.ringSwitch))
    (front : (k.zerocheck, k.lincheck, k.ringSwitch) = (l.zerocheck, l.lincheck, l.ringSwitch)) :
    startBatch points h u k = startBatch points h v l := by
  simp only [Prod.mk.injEq] at sent front
  simp only [startBatch, cover, MaskedMessages.over, checkFront, sent.1, sent.2.1, sent.2.2,
    front.1, front.2.1, front.2.2]

/-- The pads may be recovered separately at each choice of the link
points and the other repetition. The word depends only on the root. -/
def SessionStartError (padding : F128) (rad : ℕ → ℕ) (second : Bool)
    (pads : LinkPoints F128 S → MaskedCoins F128 S → Fin (padCount S) → F128)
    (word : List Digest → ℕ → List Word) (c : MaskedSessionCoins F128 S)
    (m : MaskedSessionResponse Digest F128 S) : Prop :=
  let k := if second then c.second else c.first
  let u := if second then m.second else m.first
  let h := pads c.points (if second then c.first else c.second)
  StartError padding (word m.root) (if second then 1 else 0) rad h
    (startBatch c.points h u.covered k.plain) k.opening u.covered

local notation "L" => hiddenLevel0 S.m

/-- Count only parsed replies. The filled responses on stopped runs
provide a causal reference family for the algebraic argument. -/
theorem masked_start_count
    (coin : Codec F128) (bits : ℕ) (digest : Codec Digest) (width : ℕ)
    (hd : (L).d ≤ 40) (cols : (L).cols + 1 ≤ (L).d) (hy : (L).tPad ≤ 2 ^ (L).cols)
    (hk : 1 < 2 ^ (L).cols + (L).tPad) (hr : 0 < (modelLevel L).padRadius (L).tPad)
    (rad : ℕ → ℕ) (within : (rad 0 : ℝ) ≤ 2 ^ (L).d * (modelLevel L).padRadius (L).tPad)
    (count : (L).lanes = lanesAt S.m 0) (pos : 0 < (L).lanes)
    (h7 : 7 ≤ S.m) (dims : S.m - 7 = (L).lanes + (L).cols)
    (elements : List F128) (uniq : elements.Nodup) (padding : F128) (second : Bool)
    (pads : LinkPoints F128 S → MaskedCoins F128 S → Fin (padCount S) → F128)
    (word : List Digest → ℕ → List Word)
    (σ : Strategy) (d : MaskedSessionResponse Digest F128 S)
    (shape : (maskedSessionPhase coin bits digest width S).Shaped d)
    (run : MaskedSessionCoins F128 S → Option (MaskedSessionResponse Digest F128 S))
    (read : ∀ c m, run c = some m → (maskedSessionPhase coin bits digest width S).sent d σ c = m) :
    let cs := everyMaskedSession elements S
    hits cs (fun c => ∃ m, run c = some m ∧ SessionStartError padding rad second pads word c m) *
      (startDraws elements S).length ≤ cs.length * startCost elements L := by
  intro cs
  let ts := startDraws elements S
  let bad := fun c => ∃ m, run c = some m ∧ SessionStartError padding rad second pads word c m
  suffices split : InBlocks cs ts (fun f => (∀ t ∈ ts, f t ∈ cs) →
      hits ts (fun t => bad (f t)) ≤ startCost elements L) from
    split.count bad _ fun _ few => few
  refine masked_repetition_blocks elements S (masked_start_blocks elements S) second ?_
  rintro f pts other ⟨same, draw⟩ mem
  by_cases support : ∃ t, t ∈ ts
  case neg =>
    rw [hits.zero _ fun t ht _ => support ⟨t, ht⟩]
    exact Nat.zero_le _
  obtain ⟨base, hb⟩ := support
  let sent := fun t => (maskedSessionPhase coin bits digest width S).sent d σ (f t)
  let k := fun t => if second then (f t).second else (f t).first
  let u := fun t => if second then (sent t).second else (sent t).first
  let h := fun t => pads (f t).points (if second then (f t).first else (f t).second)
  let b := fun t => startBatch (f t).points (h t) (u t).covered (k t).plain
  have fit : ∀ t, (f t).Fit := by
    intro t
    have fb := fit_maskedSession (mem base hb)
    have eq := other t base
    have move := (same base t).2
    cases second
    · exact ⟨move fb.1, (congrArg MaskedCoins.Fit eq).mpr fb.2⟩
    · exact ⟨(congrArg MaskedCoins.Fit eq).mpr fb.1, move fb.2⟩
  have front (t v) : ((k t).plain.zerocheck, (k t).plain.lincheck, (k t).plain.ringSwitch) =
      ((k v).plain.zerocheck, (k v).plain.lincheck, (k v).plain.ringSwitch) := by
    have e := (same t v).1
    simp only [Prod.mk.injEq] at e ⊢
    exact ⟨e.1, e.2.1, e.2.2.1⟩
  have order := fun t v => masked_opening_order coin bits digest width σ d second (f t) (f v)
    (fit t) (fit v) (pts t v) (by intro e; simpa only [e, ↓reduceIte] using other t v) (front t v)
  refine (hits.mono _ ?_).trans (start_bound coin bits digest width hd cols hy hk hr rad within
    count pos h7 dims elements uniq (b base) padding (word (sent base).root) (if second then 1 else 0)
    (h base) (fun t => (k t).opening) (fun t => (u t).covered) ?_ ?_ draw ?_ (fun t v => (order t v).2.2))
  · rintro t ⟨m, parsed, err⟩
    rw [← read _ _ parsed] at err
    change StartError padding (word (sent t).root) _ rad (h t) (b t) (k t).opening (u t).covered at err
    have root : (sent t).root = (sent base).root :=
      (masked_sent_order coin bits digest width σ d _ _ (fit t) (fit base) (pts t base)).1
    have padsEq : h t = h base := congrArg₂ pads (pts t base) (other t base)
    have batch : b t = b base := by
      unfold b
      rw [pts t base, padsEq]
      exact startBatch_congr _ _ _ _ _ _ (order t base).2.1 (front t base)
    rwa [root, padsEq, batch] at err
  · intro t
    have fk : (k t).Fit := by
      cases second
      · exact (fit t).1
      · exact (fit t).2
    exact fk.1.1
  · intro t v
    have e := (same t v).1
    simp only [Prod.mk.injEq] at e
    exact e.2.2.2
  · intro t
    have valid : (maskedSessionPhase coin bits digest width S).Shaped (sent t) :=
      Phase.fill_shaped _ d _ shape
    have both := (maskedSessionPhase_shaped coin bits digest width _ _).mp valid
    cases second
    · exact both.1
    · exact both.2

end Constructions.FlockTyped.Deployed
