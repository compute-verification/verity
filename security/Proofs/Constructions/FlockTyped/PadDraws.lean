module

public import Proofs.Constructions.FlockTyped.MaskedInnerDraws
public import Proofs.Constructions.FlockTyped.MaskedInnerBound

/-! The two times at which the pad argument fixes a commitment. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Common

variable {F : Type} {S : Constraints}

abbrev ColumnPrefix (F : Type) (S : Constraints) := LinkPoints F S × MaskedCoins F S

def columnPrefix (second : Bool) (c : MaskedSessionCoins F S) : ColumnPrefix F S :=
  (c.points, if second then c.first else c.second)

def columnJoin (second : Bool) (p : ColumnPrefix F S) (k : MaskedCoins F S) :
    MaskedSessionCoins F S :=
  if second then ⟨p.1, p.2, k⟩ else ⟨p.1, k, p.2⟩

theorem column_back (second : Bool) (p : ColumnPrefix F S) (k : MaskedCoins F S) :
    columnPrefix second (columnJoin second p k) = p := by cases second <;> rfl

def columnPrefixes (elements : List F) (S : Constraints) :=
  Transfer.pairs (draws (draws elements (24 + S.blocksLog)) 2) (maskedDraws elements S)

/-- Resample the chosen repetition, keeping the other draw and the links fixed. -/
theorem column_split (elements : List F) (S : Constraints) (second : Bool) :
    Splits (everyMaskedSession elements S) (columnPrefixes elements S)
      (maskedDraws elements S) (columnJoin second) := by
  unfold Splits everyMaskedSession columnPrefixes
  simp only [Transfer.pairs, List.map_flatMap, List.flatMap_assoc, List.flatMap_map,
    List.map_map, Function.comp_def]
  refine List.Perm.flatMap_left _ fun p _ => ?_
  cases second
  · exact flatMap_map_swap (fun a b => (⟨p, a, b⟩ : MaskedSessionCoins F S)) _ _
  · exact List.Perm.refl _

abbrev SealPrefix (F : Type) (S : Constraints) :=
  ColumnPrefix F S × RepetitionCoins F S × (Wide F × Wide F) × F × (Fin 10 → F)

def sealPrefix (second : Bool) (c : MaskedSessionCoins F S) : SealPrefix F S :=
  let k := if second then c.second else c.first
  (columnPrefix second c, k.plain, k.pair, k.inner.sacrifice, fun j => k.inner.batch.getD j.val k.inner.β)

def sealJoin (second : Bool) (p : SealPrefix F S) (y : F × (Fin innerQueries → F)) :=
  let (base, plain, pair, ε, γ) := p
  innerSession second base.1 base.2 plain pair ⟨ε, List.ofFn γ, y.1, List.ofFn y.2⟩

theorem seal_back (second : Bool) (p : SealPrefix F S) (y : F × (Fin innerQueries → F)) :
    sealPrefix second (sealJoin second p y) = p := by
  rcases p with ⟨⟨pts, other⟩, plain, pair, ε, γ⟩
  cases second <;> simp only [sealPrefix, sealJoin, columnPrefix, innerSession, Bool.false_eq_true,
    ↓reduceIte, getD_ofFn]

def sealPrefixes (elements : List F) (S : Constraints) :=
  Transfer.pairs (columnPrefixes elements S)
    (Transfer.pairs (everyRepetition elements (hiddenSchedule S.m) S)
      (Transfer.pairs (Transfer.pairs (wides elements) (wides elements))
        (Transfer.pairs elements (draws elements 10))))

def sealSuffixes (elements : List F) := Transfer.pairs elements (draws elements innerQueries)

/-- After the seal, only the evaluation challenge and column positions vary. -/
theorem seal_split (elements : List F) (S : Constraints) (second : Bool) :
    Splits (everyMaskedSession elements S) (sealPrefixes elements S)
      (sealSuffixes elements) (sealJoin second) := by
  refine (column_split elements S second).trans ?_
  simp only [sealPrefixes, sealSuffixes, maskedDraws, everyInner_eq, seqs_draws elements innerQueries,
    Transfer.pairs, List.map_flatMap, List.flatMap_assoc, List.flatMap_map, List.map_map, Function.comp_def]
  cases second <;> exact List.Perm.refl _

end Constructions.FlockTyped
