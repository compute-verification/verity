import Proofs.Constructions.FlockTyped.OpeningLevelsAgree

/-! **The opening's honest messages are fixed by the coins before them** (`opening_causal`): its point and batching
coin fix level 0's front, the levels below the last agree from it (`levels_agree`), and the last level from the front
they leave. -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Rounds

/-! ## The opening -/

section opening
variable {E Digest : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] [Inhabited Digest]
  (ω : Nat → E) (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest) (low : E → Nat)
  (saltBits : Nat) (pack : Word → E) (unpack : E → Word)

/-- The opening's messages, in the order it computes them. -/
theorem opening_view (S : Constraints) (w : Witness S) (b : Batched E E S) (c : OpeningCoins E) :
    (opening ω node leaf low saltBits pack unpack S w b c).2 =
      let sch := schedule S.m
      let g := packed pack w
      let ff := firstFront S g b c
      let lv := levelsFrom ω node leaf low saltBits unpack sch w.tape ff.1
        (commit ω node leaf unpack (sch.getD 0 ⟨0, 0, 0, 0⟩) g (saltsAt saltBits sch w.tape 0)).1 c.folds
      let r := lv.1.rounds false c.rounds
      ⟨ff.2, ff.1.message, lv.2.2.1, r.2, (List.range (2 * r.1.size)).map (splitOf r.1.word)⟩ :=
  rfl

omit [Inv E] [Extension E] in
theorem firstFront_value (S : Constraints) (g : Nat → E) (b : Batched E E S) (c : OpeningCoins E) :
    (firstFront S g b c).2 = (sample g c.point).2 := rfl

omit [Inv E] [Extension E] in
theorem firstFront_congr (S : Constraints) (g : Nat → E) (b : Batched E E S) {c c' : OpeningCoins E}
    (hp : c.point = c'.point) (hb : c.batch = c'.batch) : firstFront S g b c = firstFront S g b c' := by
  simp only [firstFront, hp, hb]

omit [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] in
theorem foldFits_of_fit (S : Constraints) (c : OpeningCoins E) (fit : c.Fit S) :
    c.folds.length = levelsAt S.m - 1 ∧ ∀ i (h : i < c.folds.length), FoldFits S.m (0 + i) c.folds[i] := by
  obtain ⟨-, ff, each, -, -⟩ := fit
  rw [length_schedule] at ff
  refine ⟨ff, fun i h => ?_⟩
  obtain ⟨g₁, g₂, g₃, g₄, g₅⟩ := each i h
  rw [schedule_getD S.m i (by omega)] at g₁ g₄ g₅
  rw [schedule_getD S.m (i + 1) (by omega)] at g₃
  simp only [List.get_eq_getElem] at g₁ g₂ g₃ g₄ g₅
  exact ⟨by simpa [lanesAt] using g₁, g₂, by simpa using g₃, by simpa using g₄, by simpa using g₅⟩

variable (coin : Codec E) (numberBits : Nat) (digest : Codec Digest) (digestBits : Nat)
  (long : ∀ e, (coin.encode e).length = numberBits) (back : ∀ e, coin.decode (coin.encode e) = some e)
include long back

/-- **The opening agrees**: its point and batching coin fix level 0's front; the levels below the last agree from it;
and the last level agrees from the front they leave. -/
theorem opening_agrees (S : Constraints) (w : Witness S) (b : Batched E E S) (c c' : OpeningCoins E) (fit : c.Fit S)
    (fit' : c'.Fit S) :
    Agrees (openingTurns S.m numberBits) (openingDraws coin numberBits c) (openingDraws coin numberBits c')
      (openingMessages coin numberBits digest digestBits S.m (opening ω node leaf low saltBits pack unpack S w b c).2)
      (openingMessages coin numberBits digest digestBits S.m (opening ω node leaf low saltBits pack unpack S w b c').2) := by
  obtain ⟨nf, fits⟩ := foldFits_of_fit S c fit
  obtain ⟨nf', fits'⟩ := foldFits_of_fit S c' fit'
  have R3 := levelsAt_ge S.m
  have lanesLast : lanesAt S.m (levelsAt S.m - 1) = 4 := by
    simp only [lanesAt, levelAt]; split <;> omega
  obtain ⟨point, batch, folds, rounds, query⟩ := c
  obtain ⟨point', batch', folds', rounds', query'⟩ := c'
  obtain ⟨fp, -, -, fr, -⟩ := fit
  obtain ⟨fp', -, -, fr', -⟩ := fit'
  rw [opening_view, opening_view]
  simp only [openingMessages, openingTurns, openingDraws, levelsFrom_eq, length_schedule, List.range_eq_range',
    List.append_assoc]
  refine agrees_append rfl rfl rfl rfl ?_ fun e => ?_
  · refine agrees_draw fun e => ?_
    obtain rfl := count_inj coin numberBits long back fp fp' e
    refine agrees_send rfl (agrees_draw fun e => ?_)
    obtain rfl := number_inj coin numberBits long back e
    exact agrees_send rfl (agrees_nil _ _ _)
  simp only [List.cons.injEq] at e
  obtain ⟨e₁, e₂, -⟩ := e
  obtain rfl := count_inj coin numberBits long back fp fp' e₁
  obtain rfl := number_inj coin numberBits long back e₂
  rw [firstFront_congr S (packed pack w) b (c := ⟨point, batch, folds', rounds', query'⟩)
    (c' := ⟨point, batch, folds, rounds, query⟩) rfl rfl]
  obtain ⟨a, ld, lm⟩ := levels_agree ω node leaf low saltBits unpack coin numberBits digest digestBits long back S.m
    numberBits (schedule S.m) w.tape (levelsAt S.m - 1) folds folds' 0 _ _ nf nf' fits fits'
  obtain ⟨-, ld', lm'⟩ := levels_agree ω node leaf low saltBits unpack coin numberBits digest digestBits long back S.m
    numberBits (schedule S.m) w.tape (levelsAt S.m - 1) folds' folds 0 _ _ nf' nf fits' fits
  refine agrees_append ld ld' lm lm' a fun e => ?_
  have reads := fun (fs : List (FoldCoins E)) (n : fs.length = levelsAt S.m - 1)
      (hf : ∀ i (h : i < fs.length), FoldFits S.m (0 + i) fs[i]) => by
    have r := reads_mapM (readFoldCoins coin numberBits S.m) (fun f => (foldDraws coin numberBits f).flatten) fs 0
      (fun i h => by
        obtain ⟨g₁, g₂, g₃, g₄, g₅⟩ := hf i h
        simpa using reads_fold coin numberBits long back S.m i fs[i] (by simpa using g₁) g₂ (by simpa using g₃)
          (by simpa using g₄) (by simpa using g₅))
    rw [n, ← flatten_flatMap'] at r
    exact r
  obtain rfl := Reads.inj (reads folds nf fits) (reads folds' nf' fits') (congrArg List.flatten e)
  have L := lanesAt_pos S.m (levelsAt S.m - 1)
  refine agrees_append (by simp [fr, drawCount_laneTurns, lanesLast]) (by simp [fr', drawCount_laneTurns, lanesLast])
    (by simp [Front.length_rounds, fr, sendCount_laneTurns, lanesLast])
    (by simp [Front.length_rounds, fr', sendCount_laneTurns, lanesLast]) ?_ fun e => ?_
  · simp only [laneTurns, lanesLast]
    exact lanes_agree coin numberBits long back false (2 * numberBits) 3 _ rounds rounds' (by omega) (by omega)
  obtain rfl := wides_inj coin numberBits long back e
  simp only [lastTurns]
  exact agrees_send rfl (agrees_nil _ _ _)

end opening

section
variable {E Digest : Type} (coin : Codec E) (numberBits : Nat) (digest : Codec Digest) (digestBits : Nat)
  [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] (packing : Packing E) (ω : Nat → E)
  (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest) (saltBits : Nat) (low : E → Nat)
  [Inhabited Digest]

/-- **`OpeningCausal`**, on codecs that write numbers of their width and read them back. -/
theorem opening_causal : ∀ (S : Constraints) (w : Witness S) (b : Batched E E S),
    (∀ e, (coin.encode e).length = numberBits) → (∀ e, coin.decode (coin.encode e) = some e) →
    Causal (openingTurns S.m numberBits) (fun c => c.Fit S) (openingDraws coin numberBits) fun c =>
      openingMessages coin numberBits digest digestBits S.m
        (opening ω node leaf low saltBits packing.pack packing.bit S w b c).2 :=
  fun S w b long back => causal_of_agrees fun c c' fit fit' =>
    opening_agrees ω node leaf low saltBits packing.pack packing.bit coin numberBits digest digestBits long back S w b c c'
      fit fit'

end

end Constructions.FlockTyped
