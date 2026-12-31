module

public import Proofs.Constructions.FlockTyped.DeployedOpeningConverse

/-! The typed check's levels on the deployed proof and the record's coins (`typedAt`), level by level (`typedAt_succ`),
with the caps and positions it lists (`typedAt_caps`, `typedAt_pos`) and the dimensions the deployed final check
refuses on (`Dims`, `typedAt_dims`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed.Converse
open Constructions.FlockTyped Constructions.FlockTyped.Deployed
open _root_.Flock (F128 F256 LigeritoProof Round LState)

section typed
variable (pack : Word → F128) (word : F128 → Word) (m : ℕ) (cap : Array ByteArray) (p : LigeritoProof)
  (rs : Array Round) (k : ℕ) (T : F128)

/-- The typed check's start, on the deployed proof and the record's coins from round k. -/
def startT : Carried F128 F128 :=
  begin T p.oodValues[0]! (unsaid p.messages[0]!) (coinsAt rs k).toList (oneAt rs (k + 1))

/-- The typed level l on the deployed proof's level, the record's coins and the openings. -/
def levelT (s : Carried F128 F128) (l : ℕ) : Carried F128 F128 × List ℕ :=
  level pack (fun x : F128 => x.lo.toNat) l (levelAt m l) (foldAt m p l)
    (foldCoinsAt rs (levelAt m l).lanes (startAt m k l)) ((openingsOf m word p).getD l ⟨[], [], []⟩) s

/-- The typed fold's step: a level, its next cap and its positions. -/
def stepT (a : Carried F128 F128 × List (List ByteArray) × List (List ℕ)) (l : ℕ) :
    Carried F128 F128 × List (List ByteArray) × List (List ℕ) :=
  ((levelT pack word m p rs k a.1 l).1, a.2.1 ++ [(foldAt m p l).cap], a.2.2 ++ [(levelT pack word m p rs k a.1 l).2])

/-- **The typed check after its first l levels.** -/
def typedAt (l : ℕ) : Carried F128 F128 × List (List ByteArray) × List (List ℕ) :=
  (List.range l).foldl (stepT pack word m p rs k) (startT p rs k T, [cap.toList], [])

theorem typedAt_succ (l : ℕ) :
    typedAt pack word m cap p rs k T (l + 1) = stepT pack word m p rs k (typedAt pack word m cap p rs k T l) l := by
  unfold typedAt
  rw [List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil]

/-- **The typed check after its first l ≥ 1 levels, from its state `a` after level 0.** -/
def typedFrom (a : Carried F128 F128 × List (List ByteArray) × List (List ℕ)) (l : ℕ) :
    Carried F128 F128 × List (List ByteArray) × List (List ℕ) :=
  (List.range' 1 (l - 1)).foldl (stepT pack word m p rs k) a

theorem typedFrom_succ (a : Carried F128 F128 × List (List ByteArray) × List (List ℕ)) (l : ℕ) (hl : 1 ≤ l) :
    typedFrom pack word m p rs k a (l + 1) = stepT pack word m p rs k (typedFrom pack word m p rs k a l) l := by
  unfold typedFrom
  rw [show l + 1 - 1 = l - 1 + 1 by omega, List.range'_concat, List.foldl_append, List.foldl_cons, List.foldl_nil]
  congr 1
  omega

/-- Flock's typed check after l ≥ 1 levels is `typedFrom` its state after level 0. -/
theorem typedAt_from (l : ℕ) (hl : 1 ≤ l) :
    typedAt pack word m cap p rs k T l = typedFrom pack word m p rs k (typedAt pack word m cap p rs k T 1) l := by
  obtain ⟨n, rfl⟩ : ∃ n, l = n + 1 := ⟨l - 1, by omega⟩
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [typedAt_succ, ih (Nat.succ_pos n)]
    exact (typedFrom_succ pack word m p rs k _ (n + 1) (Nat.succ_pos n)).symm

/-- The lane coins of level l. -/
def lanesOf (l : ℕ) : List (Wide F128) := widesFrom rs (startAt m k l) (levelAt m l).lanes

/-- A typed level, written out. -/
theorem levelT_eq (s : Carried F128 F128) (l : ℕ) :
    levelT pack word m p rs k s l =
      (⟨join (join (join (lanes s.claim (foldAt m p l).rounds (lanesOf m rs k l))
          ⟨p.oodValues[2 * l + 1]!, Sent.zero F128⟩ (unsaid p.messages[msgAt m l + (levelAt m l).lanes]!)
            (oneAt rs (startAt m k l + (levelAt m l).lanes + 1)))
          ⟨p.oodValues[2 * l + 2]!, Sent.zero F128⟩ (unsaid p.messages[msgAt m l + (levelAt m l).lanes + 1]!)
            (oneAt rs (startAt m k l + (levelAt m l).lanes + 3)))
          (Wide.lift (enforced pack (lanesOf m rs k l)
            (coinsAt rs (startAt m k l + (levelAt m l).lanes + 4 + 1)).toList
            ((openingsOf m word p).getD l ⟨[], [], []⟩).rows))
          (unsaid p.messages[msgAt m l + (levelAt m l).lanes + 2]!)
          (oneAt rs (startAt m k l + (levelAt m l).lanes + 4 + 2)),
        if l = 0 then s.levels else s.levels ++ [lanesOf m rs k l],
        s.samples ++ [⟨(coinsAt rs (startAt m k l + (levelAt m l).lanes)).toList,
            oneAt rs (startAt m k l + (levelAt m l).lanes + 1), some l⟩,
          ⟨(coinsAt rs (startAt m k l + (levelAt m l).lanes + 2)).toList,
            oneAt rs (startAt m k l + (levelAt m l).lanes + 3), some l⟩],
        s.cons ++ [⟨(levelAt m l).cols,
          positions (fun x : F128 => x.lo.toNat) (levelAt m l)
            (coinsAt rs (startAt m k l + (levelAt m l).lanes + 4)).toList,
          (coinsAt rs (startAt m k l + (levelAt m l).lanes + 4 + 1)).toList,
          oneAt rs (startAt m k l + (levelAt m l).lanes + 4 + 2), l⟩]⟩,
        positions (fun x : F128 => x.lo.toNat) (levelAt m l)
          (coinsAt rs (startAt m k l + (levelAt m l).lanes + 4)).toList) :=
  level_eq pack _ l _ _ _ _ s _ _ _ _ _ _ _ _ rfl rfl

/-- The caps the typed fold lists after its first l levels: the commitment's, then each recursive cap. -/
theorem typedAt_caps : ∀ l, (typedAt pack word m cap p rs k T l).2.1 =
    (List.range (l + 1)).map fun j => (capOf cap p j).toList
  | 0 => by simp [typedAt, capOf]
  | l + 1 => by
    rw [typedAt_succ]
    simp only [stepT, typedAt_caps l, List.range_succ (n := l + 1), List.map_append, List.map_cons, List.map_nil]
    simp [capOf, foldAt]

theorem posOf_eq (l : ℕ) (hl : l + 1 < levelsAt m) : posOf m rs k l =
    positions (fun x : F128 => x.lo.toNat) (levelAt m l)
      (coinsAt rs (startAt m k l + (levelAt m l).lanes + 4)).toList := by
  unfold posOf
  rw [ite_eq_left hl]

/-- The positions the typed fold lists after its first l levels, below the last. -/
theorem typedAt_pos : ∀ l, l < levelsAt m → (typedAt pack word m cap p rs k T l).2.2 =
    (List.range l).map (posOf m rs k)
  | 0, _ => rfl
  | l + 1, hl => by
    rw [typedAt_succ]
    simp only [stepT, typedAt_pos l (by omega), levelT_eq, List.range_succ (n := l), List.map_append, List.map_cons,
      List.map_nil, posOf_eq m rs k l hl]

end typed

/-! ## The dimensions -/

/-- **What the deployed final check's dimension refusals read** of the typed state after l levels: l − 1 levels of
lane coins, four each; every sample's point is level 0's, of m − 7 coordinates, or a later table's, of its columns'
bits and one more; and every level's queries are its own, within its consistency coins' table. -/
def Dims (m l : ℕ) (s : Carried F128 F128) : Prop :=
  s.levels.length = l - 1 ∧ (∀ x ∈ s.levels, x.length = 4) ∧
    (∀ o ∈ s.samples, (o.split = none ∧ o.point.length = m - 7) ∨
      ∃ j, j < l ∧ o.split = some j ∧ o.point.length = (levelAt m j).cols + 1) ∧
    ∀ cs ∈ s.cons, cs.start < l ∧ cs.cols = (levelAt m cs.start).cols ∧ cs.positions.length ≤ 2 ^ cs.alpha.length

theorem levelAt_lanes (m l : ℕ) (hl : l ≠ 0) : (levelAt m l).lanes = 4 := by simp [levelAt, hl]

theorem lanesOf_length (m : ℕ) (rs : Array Round) (k l : ℕ) : (lanesOf m rs k l).length = (levelAt m l).lanes := by
  simp [lanesOf, widesFrom]

theorem typedAt_dims (pack : Word → F128) (word : F128 → Word) (m : ℕ) (cap : Array ByteArray) (p : LigeritoProof)
    (C : Array (Array F128)) (k : ℕ) (T : F128) (hans : Answered m C k) :
    ∀ l, l < levelsAt m → Dims m l (typedAt pack word m cap p (roundsOf C) k T l).1
  | 0, _ => by
    refine ⟨rfl, by simp [typedAt, startT, begin], ?_, by simp [typedAt, startT, begin]⟩
    simp only [typedAt, List.range_zero, List.foldl_nil, startT, begin, List.mem_singleton]
    rintro o rfl
    exact .inl ⟨rfl, by simp [coinsAt_roundsOf, hans.point]⟩
  | l + 1, hl => by
    obtain ⟨d1, d2, d3, d4⟩ := typedAt_dims pack word m cap p C k T hans l (by omega)
    rw [typedAt_succ, stepT, levelT_eq]
    refine ⟨?_, ?_, ?_, ?_⟩
    · by_cases h0 : l = 0
      · simp [h0] at d1 ⊢
        exact d1
      · simp [h0, d1]
        omega
    · intro x hx
      by_cases h0 : l = 0
      · subst h0
        exact d2 x hx
      · simp only [h0, ↓reduceIte, List.mem_append, List.mem_singleton] at hx
        rcases hx with hx | rfl
        · exact d2 x hx
        · rw [lanesOf_length, levelAt_lanes m l h0]
    · intro o ho
      simp only [List.mem_append, List.mem_cons, List.not_mem_nil, or_false] at ho
      have s0 := (hans.samples l hl).1
      have s1 := (hans.samples l hl).2.2.1
      rcases ho with ho | rfl | rfl
      · rcases d3 o ho with h | ⟨j, hj, h⟩
        · exact .inl h
        · exact .inr ⟨j, by omega, h⟩
      · exact .inr ⟨l, by omega, rfl, by simp [coinsAt_roundsOf, s0]⟩
      · exact .inr ⟨l, by omega, rfl, by simp [coinsAt_roundsOf, s1]⟩
    · intro cs hcs
      simp only [List.mem_append, List.mem_singleton] at hcs
      rcases hcs with hcs | rfl
      · obtain ⟨a, b, e⟩ := d4 cs hcs
        exact ⟨by omega, b, e⟩
      · dsimp only
        refine ⟨by omega, rfl, batching_fit _ _ _ _ ?_⟩
        have := (hans.queries l (by omega)).2.1
        unfold queryAt at this
        rw [ite_eq_left hl] at this
        simpa [coinsAt_roundsOf] using this

end Constructions.FlockTyped.Deployed.Converse
