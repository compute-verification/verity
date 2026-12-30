import Proofs.Constructions.FlockTyped.SessionCausal
import Proofs.Constructions.FlockTyped.MaskedBack
import Proofs.Constructions.FlockTyped.MaskedCoins

/-! **The masked session's answer is fixed by the coins before each message** (`maskedSession_agrees`), on any opening
and tape: a repetition's front through its pads (`front_agrees_over`), its masked opening (`hiddenOpening_agrees`:
level 0's lanes, the pair's sums and coins, level 0's close, Flock's levels from level 1 on and the last level), and the
inner argument once every coin before it is the same. -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Rounds

/-- Agreement carried to the values a message writes: where the writing is one to one, the messages of any values
of them by their index agree. -/
theorem agrees_of_inj {X Y : Type} {ts : List Move} {d d' : List Message} {g : X → Message}
    (inj : ∀ a b, g a = g b → a = b) {xs xs' : List X} (a : Agrees ts d d' (xs.map g) (xs'.map g))
    (φ : Nat → X → Y) (g' : Y → Message) :
    Agrees ts d d' ((xs.mapIdx φ).map g') ((xs'.mapIdx φ).map g') := by
  intro k same
  have h := a k same
  rw [List.getElem?_map, List.getElem?_map] at h
  rw [List.getElem?_map, List.getElem?_map, List.getElem?_mapIdx, List.getElem?_mapIdx, Option.map_injective inj h]

section front
variable {E Digest : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1] (coin : Codec E) (numberBits : Nat)
  (long : ∀ e, (coin.encode e).length = numberBits) (back : ∀ e, coin.decode (coin.encode e) = some e)
  (lagrange : E → Fin 64 → E) (skip : SkipDomain E) (pinned : Fin 7 → E) (packing : Packing E)
include long back

local notation "num" => Format.number coin numberBits

/-- **The first three phases agree through any map of the covered numbers at their slots**, `o` and `o'` any
openings' messages. -/
theorem front_agrees_over (S : Constraints) (z : Table S) (links : Fin (2 * S.regions.length) → Claim E E S)
    (f : Slot S → E → E) (o o' : HiddenResponse Digest E E) (c c' : RepetitionCoins E S) :
    let msgs := fun (o : HiddenResponse Digest E E) (c : RepetitionCoins E S) =>
      let ev := zerocheck lagrange skip pinned S z c.zerocheck
      let ab := lincheck lagrange S z ev.1 c.lincheck
      let sw := ringSwitch packing S z (gather ab.1 (ev.1.cClaim lagrange) links) c.ringSwitch
      let m := (⟨ev.2, ab.2, sw.2, o⟩ : MaskedMessages Digest E E S).over f id
      frontMessages coin numberBits S m.zerocheck m.lincheck m.ringSwitch
    Agrees (frontTurns S numberBits) (frontDraws coin numberBits c) (frontDraws coin numberBits c') (msgs o c)
      (msgs o' c') := by
  intro msgs
  obtain ⟨⟨outer, zc, ρ⟩, ⟨α, β, last, lr⟩, rc, op⟩ := c
  obtain ⟨⟨outer', zc', ρ'⟩, ⟨α', β', last', lr'⟩, rc', op'⟩ := c'
  simp only [msgs, frontTurns, frontDraws, frontMessages, MaskedMessages.over, List.append_assoc]
  refine agrees_append rfl rfl rfl rfl ?_ fun e => ?_
  · refine agrees_draw fun e => ?_
    obtain rfl := vector_inj coin numberBits long back e
    exact agrees_send rfl (agrees_draw fun _ => agrees_nil _ _ _)
  simp only [List.cons.injEq] at e
  obtain ⟨e₁, e₂, -⟩ := e
  obtain rfl := vector_inj coin numberBits long back e₁
  obtain rfl := number_inj coin numberBits long back e₂
  refine agrees_append (by simp [drawCount_rounds]) (by simp [drawCount_rounds]) (by simp [sendCount_rounds])
    (by simp [sendCount_rounds]) (agrees_rounds (num).write (fun _ _ => number_inj coin numberBits long back) numberBits
      ρ ρ' _ _ fun i h => by
        have r : (zerocheck lagrange skip pinned S z ⟨outer, zc, ρ⟩).2.rounds i =
            (zerocheck lagrange skip pinned S z ⟨outer, zc, ρ'⟩).2.rounds i := by
          simp only [zerocheck]; exact zerocheckFrom_before _ _ _ _ ρ ρ' i h
        simp only [r]) fun e => ?_
  obtain rfl := numbers_inj coin numberBits long back e
  refine agrees_append rfl rfl rfl rfl
    (agrees_send rfl (agrees_draw fun _ => agrees_draw fun _ => agrees_nil _ _ _)) fun e => ?_
  simp only [List.cons.injEq] at e
  obtain ⟨e₁, e₂, -⟩ := e
  obtain rfl := number_inj coin numberBits long back e₁
  obtain rfl := number_inj coin numberBits long back e₂
  refine agrees_append (by simp [drawCount_rounds]) (by simp [drawCount_rounds]) (by simp [sendCount_rounds])
    (by simp [sendCount_rounds]) (agrees_rounds (num).write (fun _ _ => number_inj coin numberBits long back) numberBits
      lr lr' _ _ fun i h => by
        have r : (lincheck lagrange S z (zerocheck lagrange skip pinned S z ⟨outer, zc, ρ⟩).1 ⟨α, β, last, lr⟩).2.rounds i =
            (lincheck lagrange S z (zerocheck lagrange skip pinned S z ⟨outer, zc, ρ⟩).1 ⟨α, β, last', lr'⟩).2.rounds i := by
          simp only [lincheck]; exact lincheckTables_before lr lr' _ _ i h
        simp only [r]) fun e => ?_
  obtain rfl := numbers_inj coin numberBits long back e
  refine agrees_append rfl rfl rfl rfl (agrees_send rfl (agrees_draw fun _ => agrees_nil _ _ _)) fun e => ?_
  simp only [List.cons.injEq] at e
  obtain rfl := number_inj coin numberBits long back e.1
  exact agrees_rfl _ _ _ _

end front


/-! ## The masked opening -/

section hidden
variable {E Digest : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] [Inhabited Digest]
  (ω : Nat → E) (padding : E) (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest) (low : E → Nat)
  (saltBits : Nat) (pack : Word → E) (unpack : E → Word)
  (coin : Codec E) (numberBits : Nat) (digest : Codec Digest) (digestBits : Nat)
  (long : ∀ e, (coin.encode e).length = numberBits) (back : ∀ e, coin.decode (coin.encode e) = some e)

local notation "num" => Format.number coin numberBits

/-- Unsplit rounds' messages at fewer coins are the first ones. -/
theorem Front.rounds_take : ∀ (f : Front E) (rs : List (Wide E)) (n : Nat),
    (f.rounds false (rs.take n)).2 = (f.rounds false rs).2.take n
  | _, [], _ => by simp [Front.rounds]
  | _, _ :: _, 0 => by simp [Front.rounds]
  | f, r :: rs, n + 1 => by
    simp only [List.take_succ_cons, Front.rounds_cons, Bool.false_and, Bool.false_eq_true, ite_false, List.take_succ_cons]
    rw [Front.rounds_take]

/-- `levelsFrom`'s fold from any levels' messages and answers: the fold's from none, after them. -/
theorem levelStep_acc (sch : List Level) (tape : List Bool) : ∀ (xs : List (Nat × FoldCoins E)) f cm acc os,
    xs.foldl (levelStep ω node leaf low saltBits unpack sch tape) (f, cm, acc, os) =
      let r := xs.foldl (levelStep ω node leaf low saltBits unpack sch tape) (f, cm, [], [])
      (r.1, r.2.1, acc ++ r.2.2.1, os ++ r.2.2.2)
  | [], _, _, _, _ => by simp
  | x :: xs, f, cm, acc, os => by
    simp only [List.foldl_cons, levelStep]
    rw [levelStep_acc sch tape xs _ _ (acc ++ _), levelStep_acc sch tape xs _ _ ([] ++ _)]
    simp

include long back

/-- **The masked opening agrees**, through any map of its covered numbers at their slots: its point and batching coin
fix level 0's front; its lane coins its lane messages and the pair's sums; the pair's coins level 0's close; level 0's
close coins the levels from level 1 on; and those the last level. -/
theorem hiddenOpening_agrees (S : Constraints) (w : Witness S) (bl : Blinds E) (rep : Nat) (b : Batched E E S)
    (f : Slot S → E → E) (k k' : HiddenCoins E) (fit : k.opening.FitAt (hiddenSchedule S.m) S)
    (fit' : k'.opening.FitAt (hiddenSchedule S.m) S) :
    Agrees (hiddenOpeningTurns S.m numberBits) (hiddenOpeningDraws coin numberBits k) (hiddenOpeningDraws coin numberBits k')
      (hiddenOpeningMessages coin numberBits digest digestBits S.m
        ((hiddenOpening ω padding node leaf low saltBits pack unpack S w bl rep b k).2.over f id))
      (hiddenOpeningMessages coin numberBits digest digestBits S.m
        ((hiddenOpening ω padding node leaf low saltBits pack unpack S w bl rep b k').2.over f id)) := by
  obtain ⟨f₀, fs, e, nf, g₁, g₂, g₃, g₄, g₅, fits, fp, fr, fq, fa⟩ := hiddenFit_levels fit
  obtain ⟨f₀', fs', e', nf', g₁', g₂', g₃', g₄', g₅', fits', fp', fr', fq', fa'⟩ := hiddenFit_levels fit'
  have R3 := levelsAt_ge S.m
  have lanesLast : lanesAt S.m (levelsAt S.m - 1) = 4 := by
    simp only [lanesAt, levelAt]; split <;> omega
  obtain ⟨⟨point, batch, folds, rounds, query⟩, ⟨p₁, p₂⟩⟩ := k
  obtain ⟨⟨point', batch', folds', rounds', query'⟩, ⟨p₁', p₂'⟩⟩ := k'
  simp only at e e' fp fp' fr fr' fq fq' fa fa'
  subst e e'
  obtain ⟨rs₀, ss₀, q₀⟩ := f₀
  obtain ⟨rs₀', ss₀', q₀'⟩ := f₀'
  simp only at g₁ g₂ g₃ g₄ g₅ g₁' g₂' g₃' g₄' g₅'
  match ss₀, ss₀', g₂, g₂' with
  | [(z₀, β₀), (z₁, β₁)], [(z₀', β₀'), (z₁', β₁')], _, _ =>
  have hr : List.range ((hiddenSchedule S.m).length - 1) = 0 :: List.range' 1 (levelsAt S.m - 2) := by
    rw [length_hiddenSchedule, List.range_eq_range', show levelsAt S.m - 1 = (levelsAt S.m - 2) + 1 by omega,
      List.range'_succ]
  have L0 := lanesAt_pos S.m 0
  obtain ⟨n₀, hn₀⟩ : ∃ n, lanesAt S.m 0 = n + 1 := ⟨lanesAt S.m 0 - 1, by omega⟩
  rw [hiddenOpening_eq, hiddenOpening_eq]
  simp only [hiddenRounds_eq, levelsFrom_eq, hr, List.modifyHead_cons, List.zip_cons_cons, List.foldl_cons,
    OpeningCoins.lanes0, List.headD_cons]
  simp only [levelStep, List.nil_append]
  rw [levelStep_acc (acc := [_]) (os := [_]), levelStep_acc (acc := [_]) (os := [_])]
  simp only [foldLevel_two, hiddenOpeningMessages, hiddenOpeningTurns, hiddenOpeningDraws,
    HiddenResponse.over, List.headD_cons, List.tail_cons, List.nil_append, List.singleton_append, List.cons_append,
    List.append_assoc, tailDraws, queryDraws, List.flatMap_cons, List.flatMap_nil, List.map_cons, List.map_nil,
    List.append_nil]
  refine agrees_draw fun e => ?_
  obtain rfl := count_inj coin numberBits long back fp fp' e
  refine agrees_send rfl (agrees_draw fun e => ?_)
  obtain rfl := number_inj coin numberBits long back e
  rw [firstFront_congr S (packed pack w) b (c := ⟨point, batch, ⟨rs₀', [(z₀', β₀'), (z₁', β₁')], q₀'⟩ :: fs', rounds',
    query'⟩) (c' := ⟨point, batch, ⟨rs₀, [(z₀, β₀), (z₁, β₁)], q₀⟩ :: fs, rounds, query⟩) rfl rfl]
  generalize firstFront S (packed pack w) b ⟨point, batch, ⟨rs₀, [(z₀, β₀), (z₁, β₁)], q₀⟩ :: fs, rounds, query⟩ = F
  refine agrees_send rfl ?_
  have rsInj : ∀ a b : Said E, (num).said.write a = (num).said.write b → a = b := fun a b h =>
    Reads.inj (reads_said coin numberBits long back a) (reads_said coin numberBits long back b) h
  have lanes := fun (rs : List (Wide E)) (h : rs.length = lanesAt S.m 0) =>
    show (Front.rounds false F.1 rs.dropLast).2 = ((Front.rounds false F.1 rs).2.take n₀) by
      rw [List.dropLast_eq_take, h, hn₀, Nat.add_sub_cancel, Front.rounds_take]
  rw [lanes rs₀ g₁, lanes rs₀' g₁']
  refine agrees_append (by simp [g₁, drawCount_laneTurns]) (by simp [g₁', drawCount_laneTurns])
    (by simp [Front.length_rounds, g₁, hn₀, sendCount_laneTurns]) (by simp [Front.length_rounds, g₁', hn₀, sendCount_laneTurns])
    ?_ fun e => ?_
  · simp only [laneTurns, hn₀, Nat.add_sub_cancel]
    exact agrees_of_inj rsInj (lanes_agree coin numberBits long back false (2 * numberBits) n₀ F.1 rs₀ rs₀'
      (by omega) (by omega)) _ _
  obtain rfl := wides_inj coin numberBits long back e
  refine agrees_send rfl (agrees_draw fun e => ?_)
  obtain rfl := wide_inj coin numberBits long back e
  refine agrees_draw fun e => ?_
  obtain rfl := wide_inj coin numberBits long back e
  have z₀l := g₃ (z₀, β₀) (by simp); have z₀l' := g₃' (z₀', β₀') (by simp)
  have z₁l := g₃ (z₁, β₁) (by simp); have z₁l' := g₃' (z₁', β₁') (by simp)
  simp only [closeTurns, List.cons_append]
  refine agrees_send rfl (agrees_draw fun e => ?_)
  obtain rfl := count_inj coin numberBits long back z₀l z₀l' e
  refine agrees_send rfl (agrees_draw fun e => ?_)
  obtain rfl := number_inj coin numberBits long back e
  refine agrees_draw fun e => ?_
  obtain rfl := count_inj coin numberBits long back z₁l z₁l' e
  refine agrees_send rfl (agrees_draw fun e => ?_)
  obtain rfl := number_inj coin numberBits long back e
  refine agrees_draw fun e => ?_
  obtain ⟨qs, al, qb⟩ := q₀
  obtain ⟨qs', al', qb'⟩ := q₀'
  simp only at g₄ g₅ g₄' g₅' e
  obtain rfl := count_inj coin numberBits long back g₄ g₄' e
  refine agrees_draw fun e => ?_
  obtain rfl := count_inj coin numberBits long back g₅ g₅' e
  refine agrees_send rfl (agrees_draw fun e => ?_)
  obtain rfl := number_inj coin numberBits long back e
  rw [List.nil_append, ← flatMap_zipIdx_succ, ← flatMap_zipIdx_succ]
  have lv := fun f cm => levels_agree ω node leaf low saltBits unpack coin numberBits digest digestBits long back S.m
    numberBits (hiddenSchedule S.m) w.tape (levelsAt S.m - 2) fs fs' 1 f cm nf nf' fits fits'
  have lv' := fun f cm => levels_agree ω node leaf low saltBits unpack coin numberBits digest digestBits long back S.m
    numberBits (hiddenSchedule S.m) w.tape (levelsAt S.m - 2) fs' fs 1 f cm nf' nf fits' fits
  have cm₀ := (hiddenCommit ω padding node leaf saltBits pack unpack S w bl).1
  refine agrees_append (lv F.1 cm₀).2.1 (lv' F.1 cm₀).2.1 ?_ ?_ ?_ fun e => ?_
  · exact (lv _ _).2.2
  · exact (lv' _ _).2.2
  · exact (lv _ _).1
  have reads := fun (fs : List (FoldCoins E)) (n : fs.length = levelsAt S.m - 2)
      (hf : ∀ i (h : i < fs.length), FoldFits S.m (1 + i) fs[i]) => by
    have r := reads_mapM (readFoldCoins coin numberBits S.m) (fun f => (foldDraws coin numberBits f).flatten) fs 1
      (fun i h => by
        obtain ⟨h₁, h₂, h₃, h₄, h₅⟩ := hf i h
        exact reads_fold coin numberBits long back S.m (1 + i) fs[i] h₁ h₂ h₃ h₄ h₅)
    rw [n, ← flatten_flatMap'] at r
    exact r
  obtain rfl := Reads.inj (reads fs nf fits) (reads fs' nf' fits') (congrArg List.flatten e)
  rw [lanesLast]
  refine agrees_append (by simp [fr, drawCount_laneTurns, lanesLast]) (by simp [fr', drawCount_laneTurns, lanesLast])
    (by simp [Front.length_rounds, fr, sendCount_laneTurns, lanesLast, lastLevel])
    (by simp [Front.length_rounds, fr', sendCount_laneTurns, lanesLast, lastLevel]) ?_ fun e => ?_
  · simp only [laneTurns, lanesLast]
    exact lanes_agree coin numberBits long back false (2 * numberBits) 3 _ rounds rounds' (by omega) (by omega)
  obtain rfl := wides_inj coin numberBits long back e
  simp only [lastTurns]
  exact agrees_send rfl (agrees_nil _ _ _)
end hidden


/-! ## A masked repetition, and the masked session -/

section session
variable {E Digest : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] [DecidableEq E]
  [Inhabited Digest] (coin : Codec E) (numberBits : Nat) (digest : Codec Digest) (digestBits : Nat)
  (lagrange : E → Fin 64 → E) (skip : SkipDomain E) (pinned : Fin 7 → E) (packing : Packing E) (ω : Nat → E)
  (padding : E) (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest)
  (tauLeaf : Word → List Bool → Digest) (saltBits : Nat) (point : Nat → E) (low : E → Nat)
  (long : ∀ e, (coin.encode e).length = numberBits) (back : ∀ e, coin.decode (coin.encode e) = some e)

local notation "num" => Format.number coin numberBits

omit [OfNat E 1] [Inv E] [Extension E] [DecidableEq E] [Inhabited Digest] in
theorem length_hiddenOpeningMessages (m : Nat) (o : HiddenResponse Digest E E) (shape : o.Shaped m) (bits : Nat) :
    (hiddenOpeningMessages coin numberBits digest digestBits m o).length = sendCount (hiddenOpeningTurns m bits) := by
  obtain ⟨value, first, lanes, ho, after, folds, last, word⟩ := o
  obtain ⟨hl, nf, each, hlast⟩ := shape
  dsimp only at hl nf each hlast
  have R3 := levelsAt_ge m
  have lanesLast : lanesAt m (levelsAt m - 1) = 4 := by
    simp only [lanesAt, levelAt]; split <;> omega
  match folds, nf, each with
  | [], nf, _ => exact absurd nf (by simp; omega)
  | f₀ :: fs, nf, each =>
  have two := (each 0 (by simp)).2
  simp only [List.getElem_cons_zero] at two
  have flen : fs.length = levelsAt m - 2 := by simp at nf; omega
  have later : (fs.zipIdx.flatMap fun p => foldMessages coin numberBits digest digestBits m (p.2 + 1) p.1).length =
      sendCount ((List.range' 1 (levelsAt m - 2)).flatMap fun l => laneTurns m l bits ++ foldTurns m l bits) := by
    rw [← flatMap_zipIdx_succ, sendCount_flatMap, List.length_flatMap, ← flen]
    have : ∀ (gs : List (Fold Digest E)) (k : Nat), (∀ i (h : i < gs.length), lanesAt m (k + i) - 1 ≤ gs[i].rounds.length ∧
        gs[i].samples.length = 2) →
        ((gs.zipIdx k).map fun p => (foldMessages coin numberBits digest digestBits m p.2 p.1).length) =
          (List.range' k gs.length).map fun l => sendCount (laneTurns m l bits ++ foldTurns m l bits) := by
      intro gs
      induction gs with
      | nil => intro _ _; rfl
      | cons g gs ih =>
        intro k h
        have g0 := h 0 (by simp)
        simp only [Nat.add_zero, List.getElem_cons_zero] at g0
        simp only [List.zipIdx_cons, List.map_cons, List.length_cons, List.range'_succ]
        rw [ih (k + 1) fun i hi => by
          have := h (i + 1) (by simp; omega)
          rw [List.getElem_cons_succ, show k + (i + 1) = k + 1 + i by omega] at this
          exact this]
        congr 1
        simp only [foldMessages, List.length_append, List.length_map, List.length_take, List.length_cons,
          List.length_nil, g0.2, sendCount_append, sendCount_laneTurns, foldTurns, closeTurns, sendCount_send,
          sendCount_draw, show sendCount [] = 0 from rfl]
        omega
    rw [this fs 1 fun i h => by
      have e := each (i + 1) (by simp; omega)
      simp only [List.getElem_cons_succ] at e
      exact ⟨by rw [Nat.add_comm 1 i]; exact e.1 (by omega), e.2⟩]
  simp only [hiddenOpeningMessages, hiddenOpeningTurns, List.headD_cons, List.tail_cons, List.length_append,
    List.length_cons, List.length_nil, List.length_map, List.length_take, two, later, hl, sendCount_append,
    sendCount_send, sendCount_draw, sendCount_laneTurns, closeTurns, lastTurns, lanesLast,
    show sendCount [] = 0 from rfl]
  have := lanesAt_pos m 0
  omega

include long back

/-- **A masked repetition agrees**: its pads' root reads no coin; its front, through its pads; its masked opening, on
the batched claim the front leaves; and the inner argument, once every coin before it is the same. -/
theorem maskedRepetition_agrees (S : Constraints) (w : Witness S) (bl : Blinds E) (rep : Nat)
    (links : Fin (2 * S.regions.length) → Claim E E S) (drawn : Pads E (padCount S)) (c c' : MaskedCoins E S)
    (fit : c.Fit) (fit' : c'.Fit) :
    Agrees (maskedRepetitionTurns S numberBits) (maskedRepetitionDraws coin numberBits c)
      (maskedRepetitionDraws coin numberBits c')
      (maskedRepetitionMessages coin numberBits digest digestBits S (maskedRepetitionResponse lagrange skip pinned packing ω
        padding node leaf tauLeaf saltBits point low S w bl rep links drawn c).1.2)
      (maskedRepetitionMessages coin numberBits digest digestBits S (maskedRepetitionResponse lagrange skip pinned packing ω
        padding node leaf tauLeaf saltBits point low S w bl rep links drawn c').1.2) := by
  obtain ⟨fo, fb, fc⟩ := fit
  obtain ⟨fo', fb', fc'⟩ := fit'
  obtain ⟨⟨zc, lc, rc, oc⟩, pr, ⟨ε, bt, β, cols⟩⟩ := c
  obtain ⟨⟨zc', lc', rc', oc'⟩, pr', ⟨ε', bt', β', cols'⟩⟩ := c'
  simp only [MaskedCoins.opening] at fo fo'
  simp only at fb fc fb' fc'
  simp only [maskedRepetitionTurns, maskedRepetitionMessages, maskedRepetitionDraws, maskedRepetitionResponse,
    List.cons_append, List.nil_append, List.append_assoc]
  simp only [MaskedCoins.opening] at *
  refine agrees_send rfl ?_
  refine agrees_append (length_frontDraws coin numberBits S _ numberBits) (length_frontDraws coin numberBits S _ numberBits)
    (length_frontMessages coin numberBits S _ _ _ numberBits) (length_frontMessages coin numberBits S _ _ _ numberBits)
    (front_agrees_over coin numberBits long back lagrange skip pinned packing S w.table links
      (fun s x => x + (closePads S drawn.h) s.index) _ _ ⟨zc, lc, rc, oc⟩ ⟨zc', lc', rc', oc'⟩) fun e => ?_
  have h := Reads.inj (reads_front coin numberBits long back S ⟨zc, lc, rc, oc⟩)
    (reads_front coin numberBits long back S ⟨zc', lc', rc', oc'⟩) (congrArg List.flatten e)
  simp only [Prod.mk.injEq] at h
  obtain ⟨rfl, rfl, rfl⟩ := h
  have cov : ∀ (h : Fin (padCount S) → E) (m : MaskedMessages Digest E E S),
      (cover h m).opening = m.opening.over (fun s x => x + h s.index) id := fun _ _ => rfl
  simp only [cov]
  have hd := fun (k : HiddenCoins E) (f : k.opening.FitAt (hiddenSchedule S.m) S) =>
    (length_hiddenOpeningDraws coin numberBits S k f).trans (drawCount_hiddenOpening S.m numberBits).symm
  refine agrees_append (hd ⟨oc, pr⟩ fo) (hd ⟨oc', pr'⟩ fo')
    (length_hiddenOpeningMessages coin numberBits digest digestBits _ _
      ((HiddenResponse.shaped_over _ _ _).mpr (hiddenOpening_shaped ω padding node leaf low saltBits _ _ S w bl rep _ _ fo))
      numberBits)
    (length_hiddenOpeningMessages coin numberBits digest digestBits _ _
      ((HiddenResponse.shaped_over _ _ _).mpr (hiddenOpening_shaped ω padding node leaf low saltBits _ _ S w bl rep _ _ fo'))
      numberBits)
    (hiddenOpening_agrees ω padding node leaf low saltBits packing.pack packing.bit coin numberBits digest digestBits long
      back S w bl rep _ _ ⟨oc, pr⟩ ⟨oc', pr'⟩ fo fo') fun e => ?_
  have h := Reads.inj (reads_hiddenOpening coin numberBits long back S ⟨oc, pr⟩ fo)
    (reads_hiddenOpening coin numberBits long back S ⟨oc', pr'⟩ fo') (congrArg List.flatten e)
  simp only [HiddenCoins.mk.injEq] at h
  obtain ⟨rfl, rfl⟩ := h
  simp only [innerTurns, innerDraws, innerMessages, List.cons_append, List.nil_append]
  refine agrees_send rfl (agrees_draw fun e => ?_)
  obtain rfl := number_inj coin numberBits long back e
  refine agrees_send rfl (agrees_draw fun e => ?_)
  obtain rfl := count_inj coin numberBits long back fb fb' e
  refine agrees_send rfl (agrees_draw fun e => ?_)
  obtain rfl := number_inj coin numberBits long back e
  exact agrees_send rfl (agrees_draw fun _ => agrees_nil _ _ _)


omit long back in
theorem maskedRepetitionResponse_shaped (S : Constraints) (w : Witness S) (bl : Blinds E) (rep : Nat)
    (links : Fin (2 * S.regions.length) → Claim E E S) (drawn : Pads E (padCount S)) (c : MaskedCoins E S) (fit : c.Fit) :
    (maskedRepetitionResponse (Digest := Digest) lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low
      S w bl rep links drawn c).1.2.covered.opening.Shaped S.m :=
  (HiddenResponse.shaped_over _ _ _).mpr (hiddenOpening_shaped ω padding node leaf low saltBits _ _ S w bl rep _ _ fit.1)

omit [OfNat E 1] [Inv E] [Extension E] [DecidableEq E] [Inhabited Digest] long back in
theorem length_maskedRepetitionMessages (S : Constraints) (r : MaskedResponse Digest E S)
    (shape : r.covered.opening.Shaped S.m) :
    (maskedRepetitionMessages coin numberBits digest digestBits S r).length = sendCount (maskedRepetitionTurns S numberBits) := by
  simp only [maskedRepetitionMessages, maskedRepetitionTurns, innerMessages, innerTurns, List.length_append,
    List.length_cons, List.length_nil, sendCount_append, sendCount_send, sendCount_draw,
    length_frontMessages coin numberBits S _ _ _ numberBits,
    length_hiddenOpeningMessages coin numberBits digest digestBits S.m _ shape numberBits, show sendCount [] = 0 from rfl]

open Verity.Security
variable {Op : Nat → Type} {Blind : Type} {width : Nat} (D : CircuitDescription Op) (commit : Commitment Blind width)
  (constraints : DecidedStatement D commit → Constraints)
  (encode : (s : DecidedStatement D commit) → Opening D (Blind := Blind) → Table (constraints s))
  (slot : DecidedStatement D commit → MaskSlot)

local notation "answer" => maskedResponse (Digest := Digest) D commit constraints encode slot lagrange skip pinned packing ω
  padding node leaf tauLeaf saltBits point low

omit long back in
theorem length_maskedSessionMessages (s : DecidedStatement D commit) (a : Opening D (Blind := Blind))
    (tape : MaskedTape E (constraints s)) (c : MaskedSessionCoins E (constraints s)) (fit : c.Fit) :
    (maskedSessionMessages coin numberBits digest digestBits (constraints s) (answer s a tape c).1).length =
      sendCount (maskedSessionTurns (constraints s) numberBits) := by
  have r := fun (r : MaskedResponse Digest E (constraints s)) (h : r.covered.opening.Shaped (constraints s).m) =>
    length_maskedRepetitionMessages coin numberBits digest digestBits (constraints s) r h
  simp only [maskedSessionMessages, maskedResponse, maskedSessionTurns, List.length_append, List.length_cons,
    List.length_nil, sendCount_append, sendCount_send, sendCount_draw, show sendCount [] = 0 from rfl,
    r _ (maskedRepetitionResponse_shaped lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low _ _ _
      _ _ _ _ fit.1),
    r _ (maskedRepetitionResponse_shaped lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low _ _ _
      _ _ _ _ fit.2)]

/-- **The masked session's answer agrees**: its cap reads no coin; its first repetition once the link points are the
same; its second once the first's coins are; what both owe once every coin is. -/
theorem maskedSession_agrees (s : DecidedStatement D commit) (a : Opening D (Blind := Blind))
    (tape : MaskedTape E (constraints s)) (c c' : MaskedSessionCoins E (constraints s)) (fit : c.Fit) (fit' : c'.Fit) :
    Agrees (maskedSessionTurns (constraints s) numberBits) (maskedSessionDraws coin numberBits c)
      (maskedSessionDraws coin numberBits c')
      (maskedSessionMessages coin numberBits digest digestBits (constraints s) (answer s a tape c).1)
      (maskedSessionMessages coin numberBits digest digestBits (constraints s) (answer s a tape c').1) := by
  obtain ⟨points, first, second⟩ := c
  obtain ⟨points', first', second'⟩ := c'
  obtain ⟨f₁, f₂⟩ := fit
  obtain ⟨f₁', f₂'⟩ := fit'
  have dr := fun (r : MaskedCoins E (constraints s)) (h : r.Fit) =>
    (drawCount_maskedRepetition coin numberBits (constraints s) numberBits r h.1).symm
  have ms := fun (r : MaskedResponse Digest E (constraints s)) (h : r.covered.opening.Shaped (constraints s).m) =>
    length_maskedRepetitionMessages coin numberBits digest digestBits (constraints s) r h
  have sh := fun (rep : Nat) (w : Witness (constraints s)) links drawn (r : MaskedCoins E (constraints s)) (h : r.Fit) =>
    maskedRepetitionResponse_shaped (Digest := Digest) lagrange skip pinned packing ω padding node leaf tauLeaf saltBits
      point low (constraints s) w tape.blinds rep links drawn r h
  simp only [maskedSessionMessages, maskedSessionTurns, maskedSessionDraws, maskedResponse, List.append_assoc]
  refine agrees_send rfl (agrees_draw fun e => ?_)
  obtain rfl := Reads.inj (reads_next_vector _ (reads_next_vector _ (reads_number coin numberBits long back) _) 2 points)
    (reads_next_vector _ (reads_next_vector _ (reads_number coin numberBits long back) _) 2 points') e
  simp only [List.append_eq, List.nil_append]
  refine agrees_append (dr first f₁) (dr first' f₁') (ms _ (sh _ _ _ _ first f₁)) (ms _ (sh _ _ _ _ first' f₁'))
    (maskedRepetition_agrees coin numberBits digest digestBits lagrange skip pinned packing ω padding node leaf tauLeaf
      saltBits point low long back _ _ _ _ _ _ first first' f₁ f₁') fun e => ?_
  obtain rfl := Reads.inj (reads_maskedRepetition coin numberBits long back _ first f₁)
    (reads_maskedRepetition coin numberBits long back _ first' f₁') (congrArg List.flatten e)
  rw [← List.append_nil (maskedRepetitionDraws coin numberBits second),
    ← List.append_nil (maskedRepetitionDraws coin numberBits second')]
  refine agrees_append (dr second f₂) (dr second' f₂') (ms _ (sh _ _ _ _ second f₂)) (ms _ (sh _ _ _ _ second' f₂'))
    (maskedRepetition_agrees coin numberBits digest digestBits lagrange skip pinned packing ω padding node leaf tauLeaf
      saltBits point low long back _ _ _ _ _ _ second second' f₂ f₂') fun e => ?_
  obtain rfl := Reads.inj (reads_maskedRepetition coin numberBits long back _ second f₂)
    (reads_maskedRepetition coin numberBits long back _ second' f₂') (congrArg List.flatten e)
  exact agrees_rfl _ _ _ _

end session

end Constructions.FlockTyped
