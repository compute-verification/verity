module

public import Proofs.Constructions.FlockTyped.FormatLaw
public import Proofs.Constructions.FlockTyped.HiddenSchedule
public import constructions.FlockTyped.MaskedFormats
public import Mathlib.Data.List.OfFn

/-! Plain and masked replies round trip through the live formats. The
same proofs handle both repetitions, with an arbitrary unread suffix. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Rounds

section lists
variable {X : Type}

theorem ofFn_getD_append (l : List X) (k : Nat) (x : X) :
    (List.ofFn fun i : Fin k => l.getD i.val x) ++ l.drop k = l ↔ k ≤ l.length := by
  constructor
  · intro h
    have := congrArg List.length h
    simp at this; omega
  · intro h
    conv_rhs => rw [← List.take_append_drop k l]
    congr 1
    refine List.ext_getElem (by simp [h]) fun i h₁ h₂ => ?_
    have : i < l.length := by simp at h₁; omega
    simp [List.getD_eq_getElem?_getD, this]

theorem ofFn_getD_eq (l : List X) (k : Nat) (x : X) :
    (List.ofFn fun i : Fin k => l.getD i.val x) = l ↔ l.length = k := by
  constructor
  · intro h; simpa using (congrArg List.length h).symm
  · rintro rfl; simp

/-- What holds of a range zipped with a list holds at each index. -/
theorem forall_zip_range' (P : Nat → X → Prop) : ∀ (l : List X) (k n : Nat), l.length = n →
    ((∀ y ∈ (List.range' k n).zip l, P y.1 y.2) ↔ ∀ i (h : i < l.length), P (k + i) l[i])
  | [], k, _, e => by simp
  | x :: l, k, _, rfl => by
    simp only [List.length_cons, List.range'_succ, List.zip_cons_cons, List.forall_mem_cons,
      forall_zip_range' P l (k + 1) _ rfl]
    constructor
    · rintro ⟨zero, h⟩ (_ | i) lt
      · exact zero
      · simpa [Nat.add_assoc, Nat.add_comm 1] using h i (by omega)
    · exact fun h => ⟨h 0 (by omega), fun i lt => by
        simpa only [Nat.add_assoc, Nat.add_comm 1, List.getElem_cons_succ] using h (i + 1) (Nat.succ_lt_succ lt)⟩

theorem forall_zip_range (P : Nat → X → Prop) (l : List X) (n : Nat) (e : l.length = n) :
    (∀ y ∈ (List.range n).zip l, P y.1 y.2) ↔ ∀ i (h : i < l.length), P i l[i] := by
  simpa [List.range_eq_range'] using forall_zip_range' P l 0 n e

end lists

section shapes
variable {E Digest : Type}

/-- An opening's response has the schedule's shape at m: a fold a level below the last, each with at least its
lanes' messages but one and two samples, and the last level with at least its lanes' but one. -/
def OpeningResponse.Shaped (m : Nat) (o : OpeningResponse Digest E) : Prop :=
  o.folds.length = levelsAt m - 1 ∧
    (∀ l (h : l < o.folds.length), lanesAt m l - 1 ≤ o.folds[l].rounds.length ∧ o.folds[l].samples.length = 2) ∧
    lanesAt m (levelsAt m - 1) - 1 ≤ o.last.length

/-- A masked opening's response has the masked schedule's shape at m: level 0's lane messages but the last; a fold a
level below the last, each with two samples and, above level 0, at least its lanes' messages but one; and the last
level with at least its lanes' but one. -/
def HiddenResponse.Shaped {A : Type} (m : Nat) (o : HiddenResponse Digest E A) : Prop :=
  o.lanes.length = lanesAt m 0 - 1 ∧ o.folds.length = levelsAt m - 1 ∧
    (∀ l (h : l < o.folds.length), (0 < l → lanesAt m l - 1 ≤ o.folds[l].rounds.length) ∧
      o.folds[l].samples.length = 2) ∧
    lanesAt m (levelsAt m - 1) - 1 ≤ o.last.length

end shapes

section
variable {E : Type} (coin : Codec E) (numberBits : Nat)
  (long : ∀ e, (coin.encode e).length = numberBits) (back : ∀ e, coin.decode (coin.encode e) = some e)
local notation "num" => Format.number coin numberBits
include long back

theorem reads_said (s : Said E) : Reads (Draws.next (num).said) ((num).said.write s) s :=
  reads_pair (reads_wide coin numberBits long back s.1) (reads_wide coin numberBits long back s.2)

end

/-- A level's answers read back. -/
theorem reads_queried {Digest : Type} (digest : Codec Digest) (digestBits : Nat)
    (rd : ∀ d, Reads (Draws.next (Format.fixed digest digestBits)) ((Format.fixed digest digestBits).write d) d)
    (q : Queried Digest) : Reads (Draws.next (Format.queried (.paths digest digestBits)))
      ((Format.queried (.paths digest digestBits)).write q) q := by
  unfold Format.queried
  rw [Format.rows_eq, Format.words_eq, Format.salts_eq, Format.paths_eq]
  exact reads_map (f := (Format.list (Format.list Format.word)).pair
      ((Format.list Format.bits).pair (Format.list (.fixedList digest digestBits))))
    (fun p => (⟨p.1, p.2.1, p.2.2⟩ : Queried Digest)) (fun q => (q.rows, q.salts, q.paths)) rfl
    (reads_pair (reads_list _ (reads_list _ reads_word) _)
      (reads_pair (reads_list _ reads_bits _) (reads_list _ (reads_fixedList rd) _)))

theorem reads_queries {Digest : Type} (digest : Codec Digest) (w : Nat)
    (rd : ∀ d, Reads (Draws.next (Format.fixed digest w)) ((Format.fixed digest w).write d) d)
    (qs : List (Queried Digest)) : Reads (Draws.next (Format.queries digest w))
      ((Format.queries digest w).write qs) qs := by
  rw [Format.queries_eq]
  exact reads_list _ (reads_queried digest w rd) qs

namespace Format
variable {E D : Type} {coin : Codec E} {bits : Nat} {digest : Codec D} {db : Nat}
  (ok : Codecs coin bits digest db)
local notation "num" => number coin bits
local notation "cap" => fixedList digest db
include ok

omit ok in
private theorem front_reads {f : Format E} (n : ∀ x, Reads (Draws.next f) (f.write x) x)
    (S : Constraints) (x : ZerocheckResponse E S × LincheckResponse E S × RingSwitchResponse E S) :
    Reads (front f S).parse ((front f S).write x) x := by
  have v := reads_next_vector _ n
  have p (y : E × E) : Reads (Draws.next (f.pair f)) ((f.pair f).write y) y :=
    reads_pair (n y.1) (n y.2)
  unfold front zerocheck lincheck ringSwitch
  exact pair_reads
    (map_reads rfl (pair_reads (frame_reads (reads_pair (v 64 _) (v 64 _)))
      (pair_reads (frames_reads p) (frame_reads (p _)))))
    (pair_reads (map_reads rfl (pair_reads (frames_reads p) (frame_reads (v 64 _))))
      (map_reads rfl (frames_reads (v 128))))

private theorem lanes_reads {X : Type} {last : Format X}
    (endOk : ∀ x, Reads (Draws.next last) (last.write x) x)
    (k : Nat) (x : (Fin (k-1) → Said E) × List (Said E) × X) :
    Reads (lanes num k last).parse ((lanes num k last).write x) x := by
  have h := reads_said coin bits ok.long ok.back
  exact pair_reads (frames_reads h) (frame_reads (reads_pair (reads_list _ h _) (endOk _)))

private theorem fold_reads (m l : Nat) (x : Fold D E)
    (shape : lanesAt m l - 1 ≤ x.rounds.length ∧ x.samples.length = 2) :
    Reads (fold num cap m l).parse ((fold num cap m l).write x) x := by
  have n := reads_number coin bits ok.long ok.back
  have d := reads_number digest db ok.longDigest ok.backDigest
  have h := reads_said coin bits ok.long ok.back
  refine map_reads ?_ (pair_reads (lanes_reads ok (reads_fixedList d) _ _)
    (pair_reads (frames_reads fun y => reads_pair (n y.1) (h y.2)) (frame_reads (h _))))
  obtain ⟨a,b,c,e⟩ := x
  exact congrArg₂ (fun r s => Fold.mk r b s e) ((ofFn_getD_append ..).mpr shape.1)
    ((ofFn_getD_eq ..).mpr shape.2)

private theorem levels_reads (m : Nat) (is : List Nat) (fs : List (Fold D E))
    (last : (Fin (lanesAt m (levelsAt m - 1) - 1) → Said E) × List (Said E) × List E)
    (len : fs.length = is.length)
    (shape : ∀ y ∈ is.zip fs, lanesAt m y.1 - 1 ≤ y.2.rounds.length ∧ y.2.samples.length = 2) :
    let f := levels coin bits digest db m is
    Reads f.parse (f.write (fs,last)) (fs,last) := by
  have n := reads_number coin bits ok.long ok.back
  dsimp only [levels]
  rw [fields_eq]
  refine pair_reads ?_ (lanes_reads ok (reads_list _ n) _ last)
  exact reads_mapM_zip (r := fun i => (fold num cap m i).parse)
    (w := fun i => (fold num cap m i).write)
    (ok := fun i x => lanesAt m i - 1 ≤ x.rounds.length ∧ x.samples.length = 2)
    is fs (fun i _ => fold_reads ok m i) len shape

private theorem opening_reads (m : Nat) (x : OpeningResponse D E) (shape : x.Shaped m) :
    let f := opening coin bits digest db m
    Reads f.parse (f.write x) x := by
  have n := reads_number coin bits ok.long ok.back
  have h := reads_said coin bits ok.long ok.back
  obtain ⟨len,fs,last⟩ := shape
  refine map_reads ?_ (pair_reads (frame_reads (n _)) (pair_reads (frame_reads (h _))
    (levels_reads ok m _ _ _ (len.trans List.length_range.symm) ?_)))
  · simp only [(ofFn_getD_append _ _ x.first).mpr last]
  · exact (forall_zip_range (fun i (f : Fold D E) => lanesAt m i - 1 ≤ f.rounds.length ∧ f.samples.length = 2) _ _ len).mpr fs

omit ok in
private theorem twice_reads {R O : Type} {root : Format (List D)} {rep : Format R Message} {owed : Format O}
    (hroot : ∀ x, Reads (Draws.next root) (root.write x) x)
    (howed : ∀ x, Reads (Draws.next owed) (owed.write x) x)
    {x : List D × R × R × O × O}
    (a : Reads rep.parse (rep.write x.2.1) x.2.1)
    (b : Reads rep.parse (rep.write x.2.2.1) x.2.2.1) :
    Reads (twice root rep owed).parse ((twice root rep owed).write x) x :=
  pair_reads (frame_reads (hroot _)) (pair_reads a (pair_reads b
    (pair_reads (frame_reads (howed _)) (frame_reads (howed _)))))

/-- Decode both ordinary repetitions, including their shared commitment. -/
theorem session_reads (S : Constraints) (r : SessionResponse D E E S)
    (s₁ : r.first.opening.Shaped S.m) (s₂ : r.second.opening.Shaped S.m) :
    let f := session coin bits digest db S
    Reads f.parse (f.write r) r := by
  have n := reads_number coin bits ok.long ok.back
  have d := reads_number digest db ok.longDigest ok.backDigest
  have rep (x : RepetitionResponse D E E S) (shape : x.opening.Shaped S.m) :
      let f := repetition coin bits digest db S
      Reads f.parse (f.write x) x :=
    map_reads rfl (pair_reads (front_reads n S _) (opening_reads ok _ _ shape))
  exact map_reads rfl (twice_reads (reads_fixedList d) (reads_queries _ _ d) (rep _ s₁) (rep _ s₂))


private theorem hidden_reads (m : Nat) (x : HiddenResponse D E E) (shape : x.Shaped m) :
    let f := hidden coin bits digest db m
    Reads f.parse (f.write x) x := by
  have n := reads_number coin bits ok.long ok.back
  have d := reads_number digest db ok.longDigest ok.backDigest
  have h := reads_said coin bits ok.long ok.back
  have w := reads_wide coin bits ok.long ok.back
  have sample := fun p : E × Said E => reads_pair (n p.1) (h p.2)
  have close := fun rs e ws s ds => reads_pair (reads_list _ h rs) (reads_pair (w e)
    (reads_pair (reads_list _ w ws) (reads_pair (h s) (reads_fixedList d ds))))
  obtain ⟨v,first,lanes,hand,after,folds,last,word⟩ := x
  have large := levelsAt_ge m
  obtain ⟨ln,len,each,lastn⟩ := shape
  cases folds with
  | nil => simp only [List.length_nil] at len; omega
  | cons f fs =>
    simp only [List.length_cons] at len
    have two := (each 0 (by simp)).2
    have size : fs.length = levelsAt m - 2 := by omega
    have rest := (forall_zip_range' (fun i (f : Fold D E) =>
      lanesAt m i - 1 ≤ f.rounds.length ∧ f.samples.length = 2) fs 1 _ size).mpr
      (fun i hi => by
        obtain ⟨width,count⟩ := each (i+1) (by simp; exact hi)
        simpa [Nat.add_comm 1] using And.intro (width (by omega)) count)
    refine map_reads ?_ (pair_reads
      (pair_reads (frame_reads (n _)) (pair_reads (frame_reads (h _)) (frames_reads h)))
      (pair_reads (frame_reads (reads_pair (w _) (w _))) (pair_reads (frame_reads (close _ _ _ _ _))
        (pair_reads (pair_reads (frames_reads sample) (frame_reads (h _)))
          (levels_reads ok m _ _ _ (size.trans List.length_range'.symm) rest)))))
    simp only [List.headD_cons,List.tail_cons,List.getElem_cons_zero] at two ⊢
    simp only [(ofFn_getD_eq _ _ first).mpr ln,(ofFn_getD_eq _ _ (v,first)).mpr two,
      (ofFn_getD_append _ _ first).mpr lastn]

private theorem maskedReply_reads (o : MaskedOpenings D E) :
    let f := maskedReply coin bits digest db
    Reads (Draws.next f) (f.write o) o := by
  have n := reads_number coin bits ok.long ok.back
  have d := reads_number digest db ok.longDigest ok.backDigest
  rw [maskedReply_eq,paths_eq]
  unfold maskedOpenings
  rw [salts_eq]
  exact reads_map _ _ rfl (reads_pair (reads_queries digest db d _) (reads_pair (n _)
    (reads_pair (reads_bits _) (reads_pair (reads_list _ (fun p => reads_pair (n p.1) (n p.2)) _)
      (reads_pair (reads_list _ reads_bits _) (reads_list _ (reads_fixedList d) _))))))

/-- Decode both masked repetitions with the openings of the pads. -/
theorem maskedSession_reads (S : Constraints) (r : MaskedSessionResponse D E S)
    (s₁ : r.first.covered.opening.Shaped S.m) (s₂ : r.second.covered.opening.Shaped S.m) :
    let f := maskedSession coin bits digest db S
    Reads f.parse (f.write r) r := by
  have n := reads_number coin bits ok.long ok.back
  have d := reads_number digest db ok.longDigest ok.backDigest
  have inside (x : InnerResponse E D) : let f := inner coin bits digest db
      Reads f.parse (f.write x) x := by
    unfold inner
    dsimp only
    rw [fields_eq]
    exact map_reads rfl (pair_reads (frame_reads (n _)) (pair_reads (frame_reads (reads_pair (n _) (n _)))
      (pair_reads (frame_reads (d _)) (frame_reads (reads_list _ n _)))))
  have rep (x : MaskedResponse D E S) (shape : x.covered.opening.Shaped S.m) :
      let f := maskedRepetition coin bits digest db S
      Reads f.parse (f.write x) x :=
    map_reads rfl (pair_reads (frame_reads (d _)) (pair_reads (front_reads n S _)
      (pair_reads (hidden_reads ok _ _ shape) (inside _))))
  exact map_reads rfl (twice_reads (reads_fixedList d) (maskedReply_reads ok) (rep _ s₁) (rep _ s₂))

end Format
end Constructions.FlockTyped
