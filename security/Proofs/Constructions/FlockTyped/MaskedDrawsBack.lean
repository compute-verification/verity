module

public import Proofs.Constructions.FlockTyped.DrawsBack
public import constructions.FlockTyped.MaskedConversation

/-! **The masked phases' laws**, `Phase`'s at `maskedSessionPhase`: the coins it reads back are those of the deployed
lengths (`maskedSessionPhase_fits`), the responses those of the masked schedule's shape (`maskedSessionPhase_shaped`);
so masked Flock's coins read back from what is drawn (`Draws.maskedSession_back`), and as many draws as its moves
draw (`masked_draws_back`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Rounds

section codecs
variable {E D : Type} (coin : Codec E) (bits : Nat) (dg : Codec D) (db : Nat)
local notation "num" => Format.number coin bits

namespace Draws
theorem hidden_eq (m : Nat) :
    (hiddenOpeningPhase coin bits dg db m).coins = hidden num m := by
  simp only [hiddenOpeningPhase,lanesPhase,closePhase,lastPhase,Phase.coins,rounds_eq,sample_eq,fold_eq,
    hidden,levels,lanes,query,bind_assoc,pure_bind]

private theorem repetition_masked (S : Constraints) :
    (maskedRepetitionPhase coin bits dg db S).coins = Draws.maskedRepetition num S := by
  simp only [maskedRepetitionPhase,innerPhase,Phase.coins,front_eq,hidden_eq,Draws.maskedRepetition,
    inner,bind_assoc,pure_bind]

theorem maskedSession_eq (S : Constraints) :
    (maskedSessionPhase coin bits dg db S).coins = Draws.maskedSession num S := by
  simp only [maskedSessionPhase,twicePhase,Phase.coins,repetition_masked,
    Draws.maskedSession,twice,bind_assoc,pure_bind]
end Draws

namespace Replies
open Format

theorem hidden_eq (m : Nat) :
    (hiddenOpeningPhase coin bits dg db m).reply = (Format.hidden coin bits dg db m).parse := by
  simp only [hiddenOpeningPhase,lanesPhase,closePhase,lastPhase,Phase.reply,rounds_eq,sample_eq,fold_eq,
    Format.hidden,Format.levels,Format.lanes,parse_map,parse_pair,parse_frame,parse_frames,parse_indexed,
    bind_assoc,pure_bind]

private theorem repetition_masked (S : Constraints) :
    (maskedRepetitionPhase coin bits dg db S).reply = (Format.maskedRepetition coin bits dg db S).parse := by
  simp only [maskedRepetitionPhase,innerPhase,Phase.reply,front_eq,hidden_eq,Format.maskedRepetition,
    Format.inner,parse_map,parse_pair,parse_frame,bind_assoc,pure_bind]

theorem maskedSession_eq (S : Constraints) :
    readMaskedSession coin bits dg db S = (Format.maskedSession coin bits dg db S).parse := by
  simp only [readMaskedSession,maskedSessionPhase,twicePhase,Phase.reply,repetition_masked,
    Format.maskedSession,Format.twice,parse_map,parse_pair,parse_frame,bind_assoc,pure_bind]
end Replies

namespace Messages
open Format

theorem hidden_eq (m : Nat) (r : HiddenResponse D E E) :
    (hiddenOpeningPhase coin bits dg db m).messages r = (Format.hidden coin bits dg db m).write r := by
  simp [hiddenOpeningPhase,lanesPhase,closePhase,lastPhase,samplePhase,Phase.messages,Phase.rounds,
    fold_eq,Phase.flatten_ofFn_single,Format.hidden,Format.levels,Format.lanes,write_pair,write_map,
    frame,frames,indexed]

private theorem repetition_masked (S : Constraints) (r : MaskedResponse D E S) :
    (maskedRepetitionPhase coin bits dg db S).messages r =
    (Format.maskedRepetition coin bits dg db S).write r := by
  simp [maskedRepetitionPhase,innerPhase,Phase.messages,front_eq,hidden_eq,Format.maskedRepetition,
    Format.inner,write_pair,write_map,frame]

theorem maskedSession_eq (S : Constraints) (r : MaskedSessionResponse D E S) :
    maskedSessionMessages coin bits dg db S r = (Format.maskedSession coin bits dg db S).write r := by
  simp [maskedSessionMessages,maskedSessionPhase,twicePhase,Phase.messages,repetition_masked,
    Format.maskedSession,Format.twice,write_pair,write_map,frame]
end Messages

end codecs

theorem length_hiddenSchedule (m : Nat) : (hiddenSchedule m).length = levelsAt m := by
  simp [hiddenSchedule, length_schedule]

theorem hiddenSchedule_zero (m : Nat) : (hiddenSchedule m).getD 0 noLevel =
    { levelAt m 0 with queries := hiddenQueries m } := by
  have := levelsAt_ge m
  simp only [hiddenSchedule, schedule]
  obtain ⟨k, hk⟩ : ∃ k, levelsAt m = k + 1 := ⟨levelsAt m - 1, by omega⟩
  rw [hk, List.range_succ_eq_map, List.map_cons, List.modifyHead_cons]
  rfl

theorem hiddenSchedule_succ (m l : Nat) (h : l + 1 < levelsAt m) :
    (hiddenSchedule m).getD (l + 1) noLevel = levelAt m (l + 1) := by
  have := levelsAt_ge m
  obtain ⟨k, hk⟩ : ∃ k, levelsAt m = k + 1 := ⟨levelsAt m - 1, by omega⟩
  have e := schedule_getD m (l + 1) h
  simp only [hiddenSchedule, schedule] at e ⊢
  rw [hk, List.range_succ_eq_map, List.map_cons] at e ⊢
  rw [List.modifyHead_cons]
  simpa [List.getD_eq_getElem?_getD] using e

section
variable {E Digest : Type}

/-- The masked opening's coins have the masked schedule's lengths: level 0 at the masked queries, each level after it
Flock's. -/
theorem hiddenFit_iff (S : Constraints) (point : List E) (batch : E) (f₀ : FoldCoins E) (fs : List (FoldCoins E))
    (rounds : List (Wide E)) (query : QueryCoins E) :
    OpeningCoins.FitAt (hiddenSchedule S.m) S ⟨point, batch, f₀ :: fs, rounds, query⟩ ↔ point.length = S.m - 7 ∧
      (f₀.rounds.length = lanesAt S.m 0 ∧ f₀.samples.length = 2 ∧
        (∀ zb ∈ f₀.samples, zb.1.length = (levelAt S.m 1).cols + 4) ∧ f₀.query.queries.length = hiddenQueries S.m ∧
        f₀.query.alpha.length = Nat.log2 (hiddenQueries S.m - 1) + 1) ∧
      (fs.length = levelsAt S.m - 2 ∧ ∀ i (h : i < fs.length), FoldFits S.m (1 + i) fs[i]) ∧
      rounds.length = lanesAt S.m (levelsAt S.m - 1) ∧
      query.queries.length = (levelAt S.m (levelsAt S.m - 1)).queries ∧
      query.alpha.length = Nat.log2 ((levelAt S.m (levelsAt S.m - 1)).queries - 1) + 1 := by
  have R3 := levelsAt_ge S.m
  have last := hiddenSchedule_succ S.m (levelsAt S.m - 2) (by omega)
  rw [show levelsAt S.m - 2 + 1 = levelsAt S.m - 1 by omega] at last
  simp only [OpeningCoins.FitAt, length_hiddenSchedule, last, lanesAt_last, List.length_cons]
  have at_ : ∀ i (h : i < levelsAt S.m - 2), _ := fun i h =>
    And.intro (hiddenSchedule_succ S.m i (by omega)) (hiddenSchedule_succ S.m (i + 1) (by omega))
  constructor
  · rintro ⟨fp, n, each, rest⟩
    refine ⟨fp, ?_, ⟨by omega, fun i h => ?_⟩, rest⟩
    · have z := each 0 (by simp)
      rwa [hiddenSchedule_zero, hiddenSchedule_succ S.m 0 (by omega)] at z
    · have z := each (i + 1) (by simpa using h)
      rw [(at_ i (by omega)).1, (at_ i (by omega)).2] at z
      rw [Nat.add_comm 1]
      exact z
  · rintro ⟨fp, zero, ⟨n, each⟩, rest⟩
    refine ⟨fp, by omega, ?_, rest⟩
    rintro (_ | i) h
    · rw [hiddenSchedule_zero, hiddenSchedule_succ S.m 0 (by omega)]
      exact zero
    · have z := each i (by omega)
      rw [Nat.add_comm 1] at z
      rw [(at_ i (by omega)).1, (at_ i (by omega)).2]
      exact z

theorem hiddenFit_cons {S : Constraints} {k : OpeningCoins E} (fit : k.FitAt (hiddenSchedule S.m) S) :
    ∃ f₀ fs, k.folds = f₀ :: fs := by
  have := levelsAt_ge S.m
  have n := fit.2.1
  rw [length_hiddenSchedule] at n
  exact List.exists_cons_of_length_pos (by omega)

/-- A masked opening's response has the masked schedule's shape at m: level 0's lane messages but the last; a fold a
level below the last, each with two samples and, above level 0, at least its lanes' messages but one; and the last
level with at least its lanes' but one. -/
def HiddenResponse.Shaped {A : Type} (m : Nat) (o : HiddenResponse Digest E A) : Prop :=
  o.lanes.length = lanesAt m 0 - 1 ∧ o.folds.length = levelsAt m - 1 ∧
    (∀ l (h : l < o.folds.length), (0 < l → lanesAt m l - 1 ≤ o.folds[l].rounds.length) ∧
      o.folds[l].samples.length = 2) ∧
    lanesAt m (levelsAt m - 1) - 1 ≤ o.last.length

variable (coin : Codec E) (numberBits : Nat) (digest : Codec Digest) (digestBits : Nat)
local notation "num" => Format.number coin numberBits
local notation "dig" => Format.fixed digest digestBits

attribute [phase] hiddenOpeningPhase innerPhase maskedRepetitionPhase maskedSessionPhase

theorem hiddenOpeningPhase_fits (S : Constraints) (k : HiddenCoins E) :
    (hiddenOpeningPhase coin numberBits digest digestBits S.m).Fits k ↔ k.opening.FitAt (hiddenSchedule S.m) S := by
  obtain ⟨⟨point, batch, folds, rounds, ⟨queries, alpha, β⟩⟩, ρ₀, ρ₁⟩ := k
  cases folds with
  | nil =>
    refine iff_of_false (fun h => by simp [hiddenOpeningPhase, Phase.Fits] at h) fun h => ?_
    obtain ⟨_, _, e⟩ := hiddenFit_cons h
    simp at e
  | cons f₀ fs =>
    obtain ⟨rs, ss, qs, al, b⟩ := f₀
    rw [hiddenFit_iff]
    simp only [hiddenOpeningPhase, closePhase, lastPhase, samplePhase, lanesPhase, Phase.rounds, Phase.Fits,
        foldPhase_fits,
      HiddenCoins.mk.injEq, OpeningCoins.mk.injEq, Prod.ext_iff, FoldCoins.mk.injEq, QueryCoins.mk.injEq,
      List.headD_cons, List.tail_cons,
      ofFn_getD_eq, cons_getD_eq, List.cons.injEq, Nat.sub_add_cancel (lanesAt_pos S.m _), List.length_range',
      implies_true,
      true_and, and_true]
    rw [and_congr_right (forall_zip_range' (fun l f => FoldFits S.m l f) fs 1 _)]
    have z := forall_two (fun z : List E × E => z.1.length = (levelAt S.m 1).cols + 4) ss ([], batch)
    tauto

theorem hiddenOpeningPhase_shaped (m : Nat) (o : HiddenResponse Digest E E) :
    (hiddenOpeningPhase coin numberBits digest digestBits m).Shaped o ↔ o.Shaped m := by
  obtain ⟨value, first, lanes, ho, after, folds, last, word⟩ := o
  have R3 := levelsAt_ge m
  cases folds with
  | nil =>
    refine iff_of_false (fun h => by simp [hiddenOpeningPhase, Phase.Shaped] at h) fun h => ?_
    have := h.2.1
    simp at this
    omega
  | cons f₀ fs =>
    obtain ⟨rs, cap, ss, b⟩ := f₀
    simp only [hiddenOpeningPhase, closePhase, lastPhase, samplePhase, lanesPhase, Phase.rounds, Phase.Shaped,
        foldPhase_shaped,
      HiddenResponse.mk.injEq, ofFn_getD_eq, ofFn_getD_append, List.headD_cons, List.tail_cons, Fold.mk.injEq,
      List.cons.injEq,
      List.length_range', implies_true, true_and, and_true, HiddenResponse.Shaped, List.length_cons]
    rw [and_congr_right (forall_zip_range' (fun l (f : Fold Digest E) => lanesAt m l - 1 ≤ f.rounds.length ∧
        f.samples.length = 2)
      fs 1 _), show fs.length + 1 = levelsAt m - 1 ↔ fs.length = levelsAt m - 2 by omega]
    have split : (∀ l (h : l < fs.length + 1), (0 < l → lanesAt m l - 1 ≤ ((⟨rs, cap, ss, b⟩ :: fs)[l]'(by simpa using
        h)).rounds.length) ∧
        ((⟨rs, cap, ss, b⟩ :: fs)[l]'(by simpa using h)).samples.length = 2) ↔ ss.length = 2 ∧
          ∀ i (h : i < fs.length), lanesAt m (1 + i) - 1 ≤ fs[i].rounds.length ∧ fs[i].samples.length = 2 := by
      constructor
      · intro h
        exact ⟨(h 0 (by simp)).2, fun i lt => by simpa [Nat.add_comm 1] using h (i + 1) (by omega)⟩
      · rintro ⟨two, h⟩ (_ | i) lt
        · simpa using two
        · simpa [Nat.add_comm 1] using h i (by omega)
    rw [split]
    tauto

theorem maskedRepetitionPhase_fits (S : Constraints) (c : MaskedCoins E S) :
    (maskedRepetitionPhase coin numberBits digest digestBits S).Fits c ↔ c.Fit := by
  obtain ⟨_, _, _, _, _, _⟩ := c
  simp only [maskedRepetitionPhase, innerPhase, Phase.Fits, hiddenOpeningPhase_fits, front_fits, ofFn_getD_eq,
    InnerCoins.mk.injEq, true_and, and_true, MaskedCoins.Fit, MaskedCoins.opening]

/-- **The coins the masked session reads back** are those of the deployed lengths. -/
theorem maskedSessionPhase_fits (S : Constraints) (c : MaskedSessionCoins E S) :
    (maskedSessionPhase coin numberBits digest digestBits S).Fits c ↔ c.Fit := by
  simp only [maskedSessionPhase, twicePhase, Phase.Fits, maskedRepetitionPhase_fits, true_and, and_true, MaskedSessionCoins.Fit]

/-- **The responses the masked session reads back** are those whose openings have the masked schedule's shape. -/
theorem maskedSessionPhase_shaped (S : Constraints) (r : MaskedSessionResponse Digest E S) :
    (maskedSessionPhase coin numberBits digest digestBits S).Shaped r ↔
      r.first.covered.opening.Shaped S.m ∧ r.second.covered.opening.Shaped S.m := by
  simp only [maskedSessionPhase, twicePhase, maskedRepetitionPhase, innerPhase, Phase.Shaped, hiddenOpeningPhase_shaped,
      front_shaped, true_and,
    and_true]

section back
variable (long : ∀ e, (coin.encode e).length = numberBits) (back : ∀ e, coin.decode (coin.encode e) = some e)
include long back

/-- **The masked session's formats read back what they write.** -/
theorem maskedSessionPhase_backs (sends : Prop) (dback : sends → ∀ d, Reads (Draws.next dig) ((dig).write d) d)
    (S : Constraints) : (maskedSessionPhase coin numberBits digest digestBits S).Backs sends := by
  have n := reads_number coin numberBits long back
  have w := reads_wide coin numberBits long back
  have s := reads_said coin numberBits long back
  have l : sends → ∀ ds, Reads (Draws.next (Format.list dig)) ((Format.list dig).write ds) ds :=
    fun h => reads_list _ (dback h)
  have c := fun (h : sends) rs e ws m ds => reads_pair (reads_list _ s rs) (reads_pair (w e)
    (reads_pair (reads_list _ w ws) (reads_pair (s m) (l h ds))))
  have salts : ∀ xs, Reads (Draws.next Format.salts) (Format.salts.write xs) xs := by
    rw [Format.salts_eq]
    exact reads_list _ reads_bits
  have paths : sends → ∀ xs, Reads (Draws.next (Format.paths digest digestBits))
      ((Format.paths digest digestBits).write xs) xs := by
    rw [Format.paths_eq]
    exact fun h => reads_list _ (reads_fixedList (dback h))
  rw [maskedSessionPhase, Format.maskedReply_eq]
  refine twicePhase_backs coin numberBits digest digestBits long back dback S _ ?_ _ fun h o =>
    reads_map _ _ rfl (reads_pair (reads_queries digest digestBits (dback h) _) (reads_pair (n _)
      (reads_pair (reads_bits _) (reads_pair (reads_list _ (fun p => reads_pair (n p.1) (n p.2)) _)
        (reads_pair (salts _) (paths h _))))))
  simp +contextual [phase, Format.fixedList, Format.fields_eq, n, w, s, l, c, dback, reads_next_vector _ n, reads_pair, reads_list _ n, reads_list _ s,
    length_number coin numberBits long, length_vector coin numberBits long, length_wide coin numberBits long]

/-- **The masked coins read back from their draws.** -/
theorem Draws.maskedSession_back (S : Constraints) (c : MaskedSessionCoins E S) (fit : c.Fit) :
    (Draws.maskedSession (Format.number coin numberBits) S).all (maskedSessionDraws coin numberBits c).flatten = some c := by
  rw [← Draws.maskedSession_eq coin numberBits .nothing 0 S]
  exact Reads.all (Phase.drawn _ (maskedSessionPhase_backs coin numberBits .nothing 0 long back False nofun S) _
    ((maskedSessionPhase_fits ..).mpr fit))

/-- **Every masked draw has its move's width**, for coins of the deployed lengths. -/
theorem maskedSessionDraws_widths (S : Constraints) (c : MaskedSessionCoins E S) (fit : c.Fit) :
    (maskedSessionDraws coin numberBits c).map List.length = drawWidths (maskedSessionTurns S numberBits) :=
  Phase.widths _ (maskedSessionPhase_backs coin numberBits .nothing 0 long back False nofun S) _
    ((maskedSessionPhase_fits ..).mpr fit)

end back

theorem maskedRepetitionTurns_eq (S : Constraints) (bits : Nat) :
    maskedRepetitionTurns S bits = .send :: (frontTurns S bits ++
      ((hiddenOpeningPhase .nothing bits .nothing 0 S.m).turns ++ (innerPhase Codec.nothing bits Codec.nothing 0).turns)) := by
  rw [show maskedRepetitionTurns S bits = (Phase.append (.send (Format.fixed Codec.nothing 0)) (.append
    (frontPhase .nothing bits S) (.append (hiddenOpeningPhase .nothing bits .nothing 0 S.m)
      (innerPhase .nothing bits .nothing 0)))).turns from rfl]
  simp only [Phase.turns_append, Phase.turns_send, List.singleton_append, frontTurns]

theorem maskedSessionTurns_eq (S : Constraints) (bits : Nat) : maskedSessionTurns S bits =
    ([.send, .draw (2 * (24 + S.blocksLog) * bits)] ++ maskedRepetitionTurns S bits) ++
      (maskedRepetitionTurns S bits ++ [.send, .send]) :=
  twicePhase_turns ..

/-- **The masked coins mix.** -/
theorem mixes_maskedSession (S : Constraints) :
    Mixes (maskedSessionDraws coin numberBits) (MaskedSessionCoins.Fit (E := E) (S := S)) := by
  have h := (maskedSessionPhase coin numberBits .nothing 0 S).mixes
  rwa [show Phase.Fits _ = MaskedSessionCoins.Fit (E := E) (S := S) from
    funext fun c => propext (maskedSessionPhase_fits ..)] at h

theorem masked_draws_back (S : Constraints) (c : MaskedSessionCoins E S) (fit : c.Fit) :
    drawsIn (maskedSessionTurns S numberBits) (maskedSessionTurns S numberBits).length =
      (maskedSessionDraws coin numberBits c).length :=
  (drawsIn_length _).trans (Phase.length_draws (maskedSessionPhase coin numberBits .nothing 0 S) c
    ((maskedSessionPhase_fits ..).mpr fit)).symm

end

end Constructions.FlockTyped
