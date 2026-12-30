import Proofs.Constructions.FlockTyped.HonestLaw
import Proofs.Constructions.FlockTyped.MaskedDrawsBack

/-! The masked response read back from its messages: `readMaskedSession` reads back `maskedSessionMessages` of every
response whose masked openings have the masked schedule's shape (`readMaskedSession_back`), and the masked session's
answer has that shape at coins of the deployed lengths (`maskedResponse_shaped`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Rounds

/-- A masked opening's response has the masked schedule's shape at m: level 0's lane messages but the last; a fold a
level below the last, each with two samples and, above level 0, at least its lanes' messages but one; and the last
level with at least its lanes' but one. -/
def HiddenResponse.Shaped {Digest E A : Type} (m : Nat) (o : HiddenResponse Digest E A) : Prop :=
  o.lanes.length = lanesAt m 0 - 1 ∧ o.folds.length = levelsAt m - 1 ∧
    (∀ l (h : l < o.folds.length), (0 < l → lanesAt m l - 1 ≤ o.folds[l].rounds.length) ∧
      o.folds[l].samples.length = 2) ∧
    lanesAt m (levelsAt m - 1) - 1 ≤ o.last.length

theorem flatMap_zipIdx_succ {F : Type} (g : Nat → F → List Message) : ∀ (xs : List F) (k : Nat),
    (xs.zipIdx (k + 1)).flatMap (fun p => g p.2 p.1) = (xs.zipIdx k).flatMap fun p => g (p.2 + 1) p.1
  | [], _ => rfl
  | x :: xs, k => by simp only [List.zipIdx_cons, List.flatMap_cons, flatMap_zipIdx_succ g xs (k + 1)]

section back
variable {E Digest : Type} (coin : Codec E) (numberBits : Nat) (digest : Codec Digest) (digestBits : Nat)
  [Add E] [Mul E] [OfNat E 0]
  (long : ∀ e, (coin.encode e).length = numberBits) (back : ∀ e, coin.decode (coin.encode e) = some e)
  (longDigest : ∀ d, (digest.encode d).length = digestBits) (backDigest : ∀ d, digest.decode (digest.encode d) = some d)

local notation "num" => Format.number coin numberBits
local notation "dig" => Format.fixed digest digestBits

include long back longDigest backDigest

omit [Add E] [Mul E] in
theorem replied_hiddenOpening (m : Nat) (o : HiddenResponse Digest E E) (shape : o.Shaped m) :
    Replied (readHiddenOpening coin numberBits digest digestBits m)
      (hiddenOpeningMessages coin numberBits digest digestBits m o) o := by
  obtain ⟨value, first, lanes, ⟨e0, e1, blinded, padding⟩, after, folds, last, word⟩ := o
  obtain ⟨hl, nf, each, hlast⟩ := shape
  dsimp only at hl nf each hlast
  have R3 := levelsAt_ge m
  match folds, nf, each with
  | [], nf, _ => exact absurd nf (by simp; omega)
  | ⟨rounds₀, cap₀, samples₀, batch₀⟩ :: fs, nf, each =>
  have two := (each 0 (by simp)).2
  simp only [List.getElem_cons_zero] at two
  match samples₀, two with
  | [s₀, s₁], _ =>
  intro rest
  have rs := reads_said coin numberBits long back
  have rn := reads_number coin numberBits long back
  have rd : ∀ d, Reads (Draws.next dig) ((dig).write d) d := reads_number digest digestBits longDigest backDigest
  have rw' := reads_wide coin numberBits long back
  have vl := replied_next (rn value)
  have fi := replied_next (rs first)
  have la := replied_listM _ _ (fun x => replied_next (rs x)) lanes
  rw [hl] at la
  have ho := replied_next (f := Format.handOver num) (reads_pair (rw' e0) (rw' e1))
  have c0 := replied_next (f := Format.close0 num dig) (reads_pair (reads_list _ rs rounds₀) (reads_pair (rw' blinded)
    (reads_pair (reads_list _ rw' padding) (reads_pair (rs after) (reads_list _ rd cap₀)))))
  have sample := fun (s : E × Said E) => replied_next (reads_pair (rn s.1) (rs s.2))
  have bt := replied_next (rs batch₀)
  have fo := replied_mapM_idx (readFold coin numberBits digest digestBits m)
    (fun l f => foldMessages coin numberBits digest digestBits m l f) fs 1 (fun i h => by
      have e := each (i + 1) (by simp; omega)
      simp only [List.getElem_cons_succ] at e
      rw [Nat.add_comm 1 i]
      exact replied_fold coin numberBits digest digestBits long back longDigest backDigest m (i + 1) fs[i]
        (e.1 (by omega)) e.2)
  have flen : fs.length = levelsAt m - 2 := by simp at nf; omega
  rw [flen, flatMap_zipIdx_succ] at fo
  have head := replied_listM _ _ (fun x => replied_next (rs x)) (last.take (lanesAt m (levelsAt m - 1) - 1))
  rw [List.length_take, Nat.min_eq_left hlast] at head
  have close := replied_next (reads_pair (reads_list _ rs (last.drop (lanesAt m (levelsAt m - 1) - 1)))
    (reads_list _ rn word))
  simp only [Replied] at vl fi la ho c0 sample bt fo head close
  simp only [hiddenOpeningMessages, readHiddenOpening, List.headD_cons, List.tail_cons, List.map_cons, List.map_nil,
    List.append_assoc, List.cons_append, List.nil_append, StateT.run_bind]
  rw [show ∀ x ms, x :: ms = [x] ++ ms from fun _ _ => rfl, vl]
  simp only [Option.bind_eq_bind, Option.bind_some]
  rw [show ∀ x ms, x :: ms = [x] ++ ms from fun _ _ => rfl, fi]
  simp only [Option.bind_some]
  rw [la]
  simp only [Option.bind_some]
  rw [show ∀ x ms, x :: ms = [x] ++ ms from fun _ _ => rfl, ho]
  simp only [Option.bind_some]
  rw [show ∀ x ms, x :: ms = [x] ++ ms from fun _ _ => rfl, c0]
  simp only [Option.bind_some]
  rw [show ∀ x ms, x :: ms = [x] ++ ms from fun _ _ => rfl, sample s₀]
  simp only [Option.bind_some]
  rw [show ∀ x ms, x :: ms = [x] ++ ms from fun _ _ => rfl, sample s₁]
  simp only [Option.bind_some]
  rw [show ∀ x ms, x :: ms = [x] ++ ms from fun _ _ => rfl, bt]
  simp only [Option.bind_some]
  rw [fo]
  simp only [Option.bind_some]
  rw [head]
  simp only [Option.bind_some]
  rw [show ∀ x ms, x :: ms = [x] ++ ms from fun _ _ => rfl, close]
  simp [List.take_append_drop]

theorem replied_maskedRepetition (S : Constraints) (r : MaskedResponse Digest E S) (shape : r.covered.opening.Shaped S.m) :
    Replied (readMaskedRepetition coin numberBits digest digestBits S)
      (maskedRepetitionMessages coin numberBits digest digestBits S r) r := by
  intro rest
  have rd : ∀ d, Reads (Draws.next dig) ((dig).write d) d := reads_number digest digestBits longDigest backDigest
  have rn := reads_number coin numberBits long back
  have pd := replied_next (rd r.pads)
  have fr := replied_front coin numberBits long back S r.covered.zerocheck r.covered.lincheck r.covered.ringSwitch
  have op := replied_hiddenOpening coin numberBits digest digestBits long back longDigest backDigest S.m _ shape
  have ic := replied_next (rn r.inner.c)
  have rσ := replied_next (reads_pair (rn r.inner.ρ) (rn r.inner.σ))
  have sl := replied_next (rd r.inner.sealed)
  have y := replied_next (reads_list _ rn r.inner.y)
  simp only [Replied] at pd fr op ic rσ sl y
  simp only [readMaskedRepetition, maskedRepetitionMessages, innerMessages, readInner, List.append_assoc,
    List.cons_append, List.nil_append, StateT.run_bind]
  rw [show ∀ x ms, x :: ms = [x] ++ ms from fun _ _ => rfl, pd]
  simp only [Option.bind_eq_bind, Option.bind_some, fr, op]
  rw [show ∀ x ms, x :: ms = [x] ++ ms from fun _ _ => rfl, ic]
  simp only [Option.bind_some]
  rw [show ∀ x ms, x :: ms = [x] ++ ms from fun _ _ => rfl, rσ]
  simp only [Option.bind_some]
  rw [show ∀ x ms, x :: ms = [x] ++ ms from fun _ _ => rfl, sl]
  simp only [Option.bind_some]
  rw [show ∀ x ms, x :: ms = [x] ++ ms from fun _ _ => rfl, y]
  rfl

/-- **The masked response read back from its messages**, where both masked openings have the masked schedule's
shape. -/
theorem readMaskedSession_back (S : Constraints) (r : MaskedSessionResponse Digest E S)
    (s₁ : r.first.covered.opening.Shaped S.m) (s₂ : r.second.covered.opening.Shaped S.m) :
    (readMaskedSession coin numberBits digest digestBits S).all (maskedSessionMessages coin numberBits digest digestBits S r) =
      some r := by
  refine Replied.all fun rest => ?_
  have rd : ∀ d, Reads (Draws.next dig) ((dig).write d) d := reads_number digest digestBits longDigest backDigest
  have rn := reads_number coin numberBits long back
  have rq : ∀ q : Queried Digest, Reads (Draws.next (Format.queried dig)) ((Format.queried dig).write q) q := fun q =>
    reads_map (f := (Format.list (Format.list Format.word)).pair
        ((Format.list (Format.list Format.bit)).pair (Format.list (Format.list dig))))
      (fun p => (⟨p.1, p.2.1, p.2.2⟩ : Queried Digest)) (fun q => (q.rows, q.salts, q.paths)) rfl
      (reads_pair (reads_list _ (reads_list _ reads_word) _)
        (reads_pair (reads_list _ (reads_list _ reads_bit) _) (reads_list _ (reads_list _ rd) _)))
  have ro : ∀ o : MaskedOpenings Digest E, Reads (Draws.next (Format.maskedOpenings num dig))
      ((Format.maskedOpenings num dig).write o) o := fun o =>
    reads_map (f := (Format.list (Format.queried dig)).pair ((num).pair ((Format.list Format.bit).pair
        ((Format.list ((num).pair num)).pair ((Format.list (Format.list Format.bit)).pair (Format.list (Format.list dig)))))))
      (fun p => (⟨p.1, ⟨p.2.1, p.2.2.1, p.2.2.2.1, p.2.2.2.2.1, p.2.2.2.2.2⟩⟩ : MaskedOpenings Digest E))
      (fun (o : MaskedOpenings Digest E) => (o.table, o.inner.τ, o.inner.salt, o.inner.columns, o.inner.salts, o.inner.paths)) rfl
      (reads_pair (reads_list _ rq _) (reads_pair (rn _) (reads_pair (reads_list _ reads_bit _)
        (reads_pair (reads_list _ (fun p => reads_pair (rn p.1) (rn p.2)) _)
          (reads_pair (reads_list _ (reads_list _ reads_bit) _) (reads_list _ (reads_list _ rd) _))))))
  have root := replied_next (reads_list _ rd r.root)
  have f₁ := replied_maskedRepetition coin numberBits digest digestBits long back longDigest backDigest S r.first s₁
  have f₂ := replied_maskedRepetition coin numberBits digest digestBits long back longDigest backDigest S r.second s₂
  have o₁ := replied_next (ro r.openings.1)
  have o₂ := replied_next (ro r.openings.2)
  simp only [Replied] at root f₁ f₂ o₁ o₂
  simp only [readMaskedSession, maskedSessionMessages, List.append_assoc, List.cons_append, List.nil_append,
    StateT.run_bind]
  rw [show ∀ x ms, x :: ms = [x] ++ ms from fun _ _ => rfl, root]
  simp only [Option.bind_eq_bind, Option.bind_some, f₁, f₂]
  rw [show ∀ x ms, x :: ms = [x] ++ ms from fun _ _ => rfl, o₁]
  simp only [Option.bind_some]
  rw [show ∀ x ms, x :: ms = [x] ++ ms from fun _ _ => rfl, o₂]
  rfl

end back

/-! ## The masked session's answer has the shape -/

section shape
variable {E Digest : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] [DecidableEq E]
  [Inhabited Digest] (ω : Nat → E) (padding : E) (node : Digest → Digest → Digest)
  (leaf : List Word → List Bool → Digest) (low : E → Nat) (saltBits : Nat) (pack : Word → E) (unpack : E → Word)

omit [DecidableEq E] in
/-- **The masked opening has the masked schedule's shape**, at coins of its lengths. -/
theorem hiddenOpening_shaped (S : Constraints) (w : Witness S) (bl : Blinds E) (rep : Nat) (b : Batched E E S)
    (k : HiddenCoins E) (fit : k.opening.FitAt (hiddenSchedule S.m) S) :
    (hiddenOpening ω padding node leaf low saltBits pack unpack S w bl rep b k).2.Shaped S.m := by
  obtain ⟨⟨point, batch, folds, rounds, query⟩, pair⟩ := k
  obtain ⟨-, ff, each, fr, -⟩ := fit
  simp only at ff each fr
  rw [length_hiddenSchedule] at ff
  have R3 := levelsAt_ge S.m
  have lanesLast : lanesAt S.m (levelsAt S.m - 1) = 4 := by
    simp only [lanesAt, levelAt]; split <;> omega
  match folds, ff, each with
  | [], ff, _ => exact absurd ff (by simp; omega)
  | f₀ :: fs, ff, each =>
  obtain ⟨g₁, -⟩ := each 0 (by simp)
  simp only [List.get_eq_getElem, List.getElem_cons_zero] at g₁
  rw [hiddenSchedule_zero] at g₁
  rw [hiddenOpening_eq]
  simp only [hiddenRounds_eq, levelsFrom_eq, OpeningCoins.lanes0, List.headD_cons, List.modifyHead_cons]
  obtain ⟨fds, e, len, shape⟩ := levelStep_shape ω node leaf low saltBits unpack (hiddenSchedule S.m) w.tape
    ((List.range ((hiddenSchedule S.m).length - 1)).zip ({ f₀ with rounds := [] } :: fs)) _ _ [] [] (fun j h => by
      simp only [List.length_zip, List.length_range, List.length_cons] at h
      rw [List.getElem_zip, List.getElem_range]
      cases j with
      | zero => simpa using (each 0 (by simp)).2.1
      | succ j => simpa using (each (j + 1) (by simp; omega)).2.1)
  rw [List.nil_append] at e
  unfold HiddenResponse.Shaped
  rw [e]
  have zl : ((List.range ((hiddenSchedule S.m).length - 1)).zip ({ f₀ with rounds := [] } :: fs)).length =
      levelsAt S.m - 1 := by
    simp only [List.length_zip, List.length_range, List.length_cons, length_hiddenSchedule]; simp at ff; omega
  refine ⟨by simp [Front.length_rounds, g₁, lanesAt, hiddenLevel], by rw [len, zl], fun l h => ?_, ?_⟩
  · have h' : l < ((List.range ((hiddenSchedule S.m).length - 1)).zip ({ f₀ with rounds := [] } :: fs)).length := by
      rw [← len]; exact h
    obtain ⟨r, two⟩ := shape l h h'
    refine ⟨fun pos => ?_, two⟩
    rw [r, List.getElem_zip]
    obtain ⟨j, rfl⟩ : ∃ j, l = j + 1 := ⟨l - 1, by omega⟩
    have := (each (j + 1) (by rw [zl] at h'; simp at ff ⊢; omega)).1
    simp only [List.get_eq_getElem, List.getElem_cons_succ] at this
    rw [hiddenSchedule_succ S.m j (by rw [zl] at h'; omega)] at this
    simp [this, lanesAt]
  · simp [Front.length_rounds, fr, lanesLast, lastLevel]

omit [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] [DecidableEq E] [Inhabited Digest] in
theorem HiddenResponse.shaped_over {A B : Type} {S : Constraints} (f : Slot S → A → B) (g : A → B)
    (o : HiddenResponse Digest E A) : (o.over f g).Shaped S.m ↔ o.Shaped S.m := by
  simp [HiddenResponse.Shaped, HiddenResponse.over]

end shape

end Constructions.FlockTyped
