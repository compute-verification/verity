module

public import Proofs.Constructions.FlockTyped.HonestRun
public import Proofs.Constructions.FlockTyped.OpeningCausal

/-! The coins the honest prover reads: those it completes from the draws so far, with the zero coins' after them, are
coins of the schedule's lengths, drawn the same up to there (`completeCoins_mixed`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Rounds

/-- **Coins completed from a prefix of their draws**, z's after it: where the draws of any two such coins mix, have the
same widths and read back, coins that fit, drawn as c up to draw j and as z after it. -/
theorem complete_mixed {C : Type} {reader : Draws C} {draws : C → List Message} {fit : C → Prop} {ws : List Nat}
    (mix : Mixes draws fit) (widths : ∀ c, fit c → (draws c).map List.length = ws)
    (back : ∀ c, fit c → reader.all (draws c).flatten = some c) {c z : C} (fc : fit c) (fz : fit z) (j : Nat) :
    ∃ c'', fit c'' ∧ draws c'' = (draws c).take j ++ (draws z).drop j ∧
      (reader.all (((draws c).take j).flatten ++ (draws z).flatten.drop ((draws c).take j).flatten.length)).getD z =
      c'' := by
  obtain ⟨c'', f'', e''⟩ := mix.2 c z fc fz j
  refine ⟨c'', f'', e'', ?_⟩
  have len : ((draws c).take j).flatten.length = ((draws z).take j).flatten.length := by
    rw [List.length_flatten, List.length_flatten, List.map_take, List.map_take, widths c fc, widths z fz]
  have cut : (draws z).flatten.drop ((draws z).take j).flatten.length = ((draws z).drop j).flatten := by
    conv => lhs; rw [← List.take_append_drop j (draws z), List.flatten_append]
    simp
  rw [len, cut, ← List.flatten_append, ← e'', back c'' f'']
  rfl

/-! ## The coins the honest prover completes -/

section complete
variable {E : Type} [OfNat E 0] (coin : Codec E) (numberBits : Nat)

theorem zeroOpeningCoins_fit (S : Constraints) : (zeroOpeningCoins (E := E) S.m).Fit S := by
  refine (OpeningCoins.fit_iff S _).mpr ⟨by simp [zeroOpeningCoins], ⟨by simp [zeroOpeningCoins], fun i h => ?_⟩,
    by simp [zeroOpeningCoins, lanesAt_last], by simp [zeroOpeningCoins], by simp [zeroOpeningCoins]⟩
  simp only [zeroOpeningCoins, List.length_map, List.length_range] at h
  simp [zeroOpeningCoins, FoldFits]

theorem zeroCoins_fit (S : Constraints) : (zeroCoins (E := E) S).Fit :=
  ⟨zeroOpeningCoins_fit S, zeroOpeningCoins_fit S⟩

variable (long : ∀ e, (coin.encode e).length = numberBits) (back : ∀ e, coin.decode (coin.encode e) = some e)
include long back

/-- **The coins the honest prover completes** from the first j draws of coins of the schedule's lengths are coins of
those lengths, drawn the same in their first j draws and as the zero coins after. -/
theorem completeCoins_mixed (S : Constraints) (c : SessionCoins E S) (fit : c.Fit) (j : Nat) :
    ∃ c'' : SessionCoins E S, c''.Fit ∧
      sessionDraws coin numberBits c'' =
        (sessionDraws coin numberBits c).take j ++ (sessionDraws coin numberBits (zeroCoins S)).drop j ∧
      completeCoins coin numberBits S ((sessionDraws coin numberBits c).take j).flatten = c'' :=
  complete_mixed (mixes_session coin numberBits S) (sessionDraws_widths coin numberBits long back S)
    (readSessionCoins_back coin numberBits long back S) fit (zeroCoins_fit S) j

end complete

section counts
open MonadAttach LawfulMonadAttach

private theorem pair_return {A B R S : Type} {p : Phase R A} {q : Phase S B} {x : A × B}
    (h : CanReturn (p.append q).coins x) :
    CanReturn p.coins x.1 ∧ CanReturn q.coins x.2 := by
  rw [Phase.coins] at h
  obtain ⟨a,ha,h⟩ := canReturn_bind_imp' h
  obtain ⟨b,hb,h⟩ := canReturn_bind_imp' h
  rw [← eq_of_canReturn_pure h]
  exact ⟨ha,hb⟩

private theorem via_return {A B R S : Type} {p : Phase R A} {r : R → S} {s : S → R}
    {f : A → B} {g : B → A} {rs : ∀ x, s (r x) = x} {fg : ∀ x, g (f x) = x} {x : B}
    (h : CanReturn (p.via r s f g rs fg).coins x) :
    CanReturn p.coins (g x) := by
  rw [Phase.coins] at h
  obtain ⟨a,ha,h⟩ := canReturn_bind_imp' h
  rwa [← eq_of_canReturn_pure h,fg]

private theorem list_return {A B R : Type} {xs : List A} {f : A → Phase R B} {ys : List B}
    (h : CanReturn (Phase.list xs f).coins ys) : ys.length = xs.length := by
  rw [Phase.coins] at h
  induction xs generalizing ys with
  | nil =>
    rw [List.mapM_nil] at h
    rw [← eq_of_canReturn_pure h]
    rfl
  | cons a xs ih =>
    rw [List.mapM_cons] at h
    obtain ⟨b,_,h⟩ := canReturn_bind_imp' h
    obtain ⟨bs,hbs,h⟩ := canReturn_bind_imp' h
    rw [← eq_of_canReturn_pure h,List.length_cons,List.length_cons,ih hbs]

variable {E : Type} (coin : Codec E) (bits : Nat) (S : Constraints)

private theorem repetition_count {c : RepetitionCoins E S}
    (h : CanReturn (repetitionPhase coin bits .nothing 0 S).coins c) :
    c.opening.folds.length = (schedule S.m).length - 1 := by
  have op := (pair_return (via_return h)).2
  have p := (pair_return (via_return op)).2
  have fs := (pair_return (pair_return (pair_return (pair_return p).2).2).2).1
  simpa only [schedule,List.length_map,List.length_range] using! list_return fs

theorem completeCoins_counts [OfNat E 0] (bs : Message) :
    let c := completeCoins coin bits S bs
    c.first.opening.folds.length = (schedule S.m).length - 1 ∧
    c.second.opening.folds.length = (schedule S.m).length - 1 := by
  unfold completeCoins
  generalize ht : (readSessionCoins coin bits S).all _ = v
  cases v with
  | none =>
    have h := zeroCoins_fit (E := E) S
    exact ⟨h.1.2.1,h.2.2.1⟩
  | some c =>
    have h : CanReturn (sessionPhase coin bits .nothing 0 S).coins c := by
      unfold Draws.all at ht
      split at ht
      · rename_i a e
        cases Option.some.inj ht
        exact ⟨_,[],e⟩
      · contradiction
    have ps := (pair_return (pair_return (via_return h)).2).2
    exact ⟨repetition_count coin bits S (pair_return ps).1,
      repetition_count coin bits S (pair_return (pair_return ps).2).1⟩

end counts
end Constructions.FlockTyped
