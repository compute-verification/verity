module

public import Proofs.Constructions.FlockTyped.SessionCausal
public import Proofs.Constructions.FlockTyped.MaskedBack
public import Proofs.Constructions.FlockTyped.MaskedCoins

/-! **The masked session's answer is fixed by the coins before each message** (`maskedSession_agrees`), on any opening
and tape: a repetition's front through its pads (`front_follows_over`), its masked opening (`hiddenOpening_follows`:
level 0's lanes, the pair's sums and coins, level 0's close, Flock's levels from level 1 on and the last level), and the
inner argument once every coin before it is the same. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Rounds

section front
variable {E Digest : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1] (coin : Codec E) (numberBits : Nat)
  (lagrange : E → Fin 64 → E) (skip : SkipDomain E) (pinned : Fin 7 → E) (packing : Packing E)

omit [Add E] [Mul E] [OfNat E 0] [OfNat E 1] in
/-- A fixed map at each slot preserves the order of any front replies. -/
theorem front_map_follows {S : Constraints} (f : Slot S → E → E)
    (m n : MaskedMessages Digest E E S)
    {c c' : ZerocheckCoins E S × LincheckCoins E S × RingSwitchCoins E S}
    (order : (frontPhase coin numberBits S).Follows c c'
      (m.zerocheck, m.lincheck, m.ringSwitch) (n.zerocheck, n.lincheck, n.ringSwitch)) :
    let u := m.over f id
    let v := n.over f id
    (frontPhase coin numberBits S).Follows c c'
      (u.zerocheck, u.lincheck, u.ringSwitch) (v.zerocheck, v.lincheck, v.ringSwitch) := by
  simp only [phase, MaskedMessages.over] at order ⊢
  grind

/-- **The first three phases follow the coins through any map of the covered numbers at their slots**, `o` and `o'` any
openings' messages. -/
theorem front_follows_over (S : Constraints) (z : Table S) (links : Fin (2 * S.regions.length) → Claim E E S)
    (f : Slot S → E → E) (o o' : HiddenResponse Digest E E) (c c' : RepetitionCoins E S) :
    let msgs := fun (o : HiddenResponse Digest E E) (c : RepetitionCoins E S) =>
      let r := honestFront lagrange skip pinned packing S z links c
      let m := (⟨r.2.1, r.2.2.1, r.2.2.2, o⟩ : MaskedMessages Digest E E S).over f id
      (m.zerocheck, m.lincheck, m.ringSwitch)
    (frontPhase coin numberBits S).Follows (c.zerocheck, c.lincheck, c.ringSwitch)
      (c'.zerocheck, c'.lincheck, c'.ringSwitch) (msgs o c) (msgs o' c') := by
  let raw := fun (o : HiddenResponse Digest E E) (c : RepetitionCoins E S) =>
    let r := honestFront lagrange skip pinned packing S z links c
    (⟨r.2.1, r.2.2.1, r.2.2.2, o⟩ : MaskedMessages Digest E E S)
  exact front_map_follows coin numberBits f (raw o c) (raw o' c')
    (front_follows coin numberBits lagrange skip pinned packing S z links c c')

end front

/-! ## The masked opening -/

section hidden
variable {E Digest : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] [Inhabited Digest]
  (ω : Nat → E) (padding : E) (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest) (low : E → Nat)
  (saltBits : Nat) (pack : Word → E) (unpack : E → Word)
  (coin : Codec E) (numberBits : Nat) (digest : Codec Digest) (digestBits : Nat)
  (long : ∀ e, (coin.encode e).length = numberBits) (back : ∀ e, coin.decode (coin.encode e) = some e)

local notation "num" => Format.number coin numberBits

omit [Inv E] in
/-- Unsplit rounds' messages at fewer coins are the first ones. -/
theorem Front.rounds_take : ∀ (f : Front E) (rs : List (Wide E)) (n : Nat),
    (f.rounds false (rs.take n)).2 = (f.rounds false rs).2.take n
  | _, [], _ => by simp [Front.rounds_nil]
  | _, _ :: _, 0 => by simp [Front.rounds_nil]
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

/-- **The masked opening follows its coins**, through any map of its covered numbers at their slots: its point and
batching coin fix level 0's front; its lane coins its lane messages and the pair's sums; the pair's coins level 0's
close; level 0's close coins the levels from level 1 on; and those the last level. -/
theorem hiddenOpening_follows (S : Constraints) (w : Witness S) (cm₀ : Committed Digest) (bl : Blinds E) (rep : Nat)
    (b : Batched E E S) (f : Slot S → E → E) (k k' : HiddenCoins E) (fit : k.opening.FitAt (hiddenSchedule S.m) S)
    (fit' : k'.opening.FitAt (hiddenSchedule S.m) S) :
    (hiddenOpeningPhase coin numberBits digest digestBits S.m).Follows k k'
      ((hiddenOpening ω node leaf low saltBits pack unpack S w cm₀ bl rep b k).2.over f id)
      ((hiddenOpening ω node leaf low saltBits pack unpack S w cm₀ bl rep b k').2.over f id) := by
  obtain ⟨⟨point, batch, folds, rounds, ⟨lq, la, lb⟩⟩, ⟨p₁, p₂⟩⟩ := k
  obtain ⟨⟨point', batch', folds', rounds', ⟨lq', la', lb'⟩⟩, ⟨p₁', p₂'⟩⟩ := k'
  obtain ⟨f₀, fs, rfl⟩ := hiddenFit_cons fit
  obtain ⟨f₀', fs', rfl⟩ := hiddenFit_cons fit'
  obtain ⟨fp, z, ⟨-, fits⟩, fr, -⟩ := (hiddenFit_iff ..).mp fit
  obtain ⟨fp', z', ⟨-, fits'⟩, fr', -⟩ := (hiddenFit_iff ..).mp fit'
  rw [← Nat.sub_add_cancel (lanesAt_pos S.m (levelsAt S.m - 1))] at fr fr'
  obtain ⟨a, r, z₀, z₁, β₀, β₁, qs, al, qb, rfl⟩ := foldFits_ofFn (lanesAt_pos S.m 0) z
  obtain ⟨a', r', z₀', z₁', β₀', β₁', qs', al', qb', rfl⟩ := foldFits_ofFn (lanesAt_pos S.m 0) z'
  obtain ⟨la₀, ls, rfl⟩ := exists_cons_ofFn fr
  obtain ⟨la₀', ls', rfl⟩ := exists_cons_ofFn fr'
  obtain ⟨point, rfl⟩ := exists_ofFn fp
  obtain ⟨point', rfl⟩ := exists_ofFn fp'
  have R3 := levelsAt_ge S.m
  have hr : List.range ((hiddenSchedule S.m).length - 1) = 0 :: List.range' 1 (levelsAt S.m - 2) := by
    rw [length_hiddenSchedule, List.range_eq_range', show levelsAt S.m - 1 = (levelsAt S.m - 2) + 1 by omega,
      List.range'_succ]
  obtain ⟨F, V, hF⟩ : ∃ (F : List E → E → Front E) (V : List E → E), ∀ c, firstFront S (packed pack w) b c =
      (F c.point c.batch, V c.point) :=
    ⟨fun p x => (firstFront S (packed pack w) b ⟨p, x, [], [], ⟨[], [], 0⟩⟩).1,
      fun p => (firstFront S (packed pack w) b ⟨p, 0, [], [], ⟨[], [], 0⟩⟩).2, fun c => Prod.ext rfl rfl⟩
  rw [hiddenOpening_eq, hiddenOpening_eq]
  simp only [hiddenRounds_eq, levelsFrom_eq, hr, hF, List.modifyHead_cons, List.zip_cons_cons, List.foldl_cons,
    OpeningCoins.lanes0, List.headD_cons]
  simp only [levelStep, List.nil_append]
  rw [levelStep_acc (acc := [_]) (os := [_]), levelStep_acc (acc := [_]) (os := [_])]
  simp only [hiddenOpeningPhase, lastPhase, lanesPhase, Phase.rounds, Phase.Follows, HiddenResponse.over,
      List.headD_cons,
    List.tail_cons, List.cons_append, List.nil_append, true_and, and_true, implies_true, forall_const, getD_ofFn,
    getD_cons, List.getD_cons_zero]
  rintro rfl
  refine ⟨rfl, ?_⟩
  rintro rfl
  refine ⟨rfl, fun e i h => ?_, ?_⟩
  · have n₀ : (List.ofFn r).length = (List.ofFn r').length := by simp
    have lanes := fun (a : Wide E) (r : Fin (lanesAt S.m 0 - 1) → Wide E) =>
      show (Front.rounds false (F (List.ofFn point) batch) (a :: List.ofFn r).dropLast).2 =
          (Front.rounds false (F (List.ofFn point) batch) (a :: List.ofFn r)).2.take (lanesAt S.m 0 - 1) by
        rw [← Front.rounds_take, List.dropLast_eq_take]; simp
    have g := Front.rounds_before false (F (List.ofFn point) batch) (a :: List.ofFn r) (a' :: List.ofFn r') i.val (by
        simp)
      (by simp) (by rw [List.take_succ_cons, List.take_succ_cons, before_take, before_take, e, h])
    simp only [lanes, List.getD_eq_getElem?_getD, List.getElem?_mapIdx, List.getElem?_take, i.isLt, ite_true, g]
  rintro ⟨⟩
  refine ⟨rfl, ?_⟩
  rintro rfl rfl
  refine ⟨close_follows ω node leaf low saltBits unpack coin numberBits _ 0 (hiddenSchedule S.m) w.tape cm₀ _ [] _ _ _
      _ z₀ z₁
    z₀' z₁' _ _ _ _ _ _ _ _ _ _ (by simp only [foldLevel_two]), fun e => ?_⟩
  simp only [Prod.mk.injEq, true_and] at e
  obtain ⟨e, rfl, rfl, rfl⟩ := e
  have h0 : (List.ofFn z₀, β₀) = (List.ofFn z₀', β₀') := congrFun e 0
  have h1 : (List.ofFn z₁, β₁) = (List.ofFn z₁', β₁') := congrFun e 1
  obtain ⟨p0, rfl⟩ := Prod.mk.inj h0
  obtain ⟨p1, rfl⟩ := Prod.mk.inj h1
  obtain rfl := List.ofFn_injective p0
  obtain rfl := List.ofFn_injective p1
  refine ⟨folds_follow ω node leaf low saltBits unpack coin numberBits digest digestBits S.m (hiddenSchedule S.m)
      w.tape 1
    (levelsAt S.m - 2) _ _ fs fs' fits fits', ?_⟩
  rintro rfl
  simp only [lastLevel]
  refine ⟨fun e i h => lanes_get _ _ _ _ _ _ i e h, ?_⟩
  rintro ⟨⟩
  rfl
end hidden

/-! ## A masked repetition, and the masked session -/

section session
variable {E Digest : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] [DecidableEq E]
  [Inhabited Digest] (coin : Codec E) (numberBits : Nat) (digest : Codec Digest) (digestBits : Nat)
  (lagrange : E → Fin 64 → E) (skip : SkipDomain E) (pinned : Fin 7 → E) (packing : Packing E) (ω : Nat → E)
  (padding : E) (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest)
  (tauLeaf : Word → List Bool → Digest) (saltBits : Nat) (point : Nat → E) (low : E → Nat)

omit [DecidableEq E] [Inv E] [Extension E] in
/-- **The inner argument follows its coins**, on any pads and rows. -/
theorem inner_follows (S : Constraints) (p : Pads E (padCount S)) (d : E) (rows : List (Equation (Affine E (padCount
    S)))) (c c' : InnerCoins E)
    (fit : c.batch.length = 10) (fit' : c'.batch.length = 10) :
    (innerPhase coin numberBits digest digestBits).Follows c c'
      (innerResponse node leaf tauLeaf packing.bit point low p d rows c).2
      (innerResponse node leaf tauLeaf packing.bit point low p d rows c').2 := by
  obtain ⟨ε, bt, β, cols⟩ := c
  obtain ⟨ε', bt', β', cols'⟩ := c'
  obtain ⟨bt, rfl⟩ := exists_ofFn fit
  obtain ⟨bt', rfl⟩ := exists_ofFn fit'
  simp only [innerPhase, Phase.Follows, getD_ofFn, true_and, and_true, implies_true, true_implies]
  refine ⟨rfl, ?_⟩
  rintro rfl
  refine ⟨rfl, ?_⟩
  rintro rfl
  refine ⟨rfl, ?_⟩
  rintro rfl
  rfl

/-- **A masked repetition follows its coins**: its pads' root reads no coin; its front, through its pads; its masked
opening, on the batched claim the front leaves; and the inner argument, once every coin before it is the same. -/
theorem maskedRepetition_follows (S : Constraints) (w : Witness S) (cm : Committed Digest) (bl : Blinds E) (rep : Nat)
    (links : Fin (2 * S.regions.length) → Claim E E S) (drawn : Pads E (padCount S)) (c c' : MaskedCoins E S)
    (fit : c.Fit) (fit' : c'.Fit) :
    let run := fun c => (maskedRepetitionResponse lagrange skip pinned packing ω node leaf tauLeaf saltBits point low S
        w cm
      bl rep links drawn c).1.2
    (maskedRepetitionPhase coin numberBits digest digestBits S).Follows c c' (run c) (run c') := by
  obtain ⟨⟨zc, lc, rc, oc⟩, pr, ic⟩ := c
  obtain ⟨⟨zc', lc', rc', oc'⟩, pr', ic'⟩ := c'
  simp only [maskedRepetitionResponse, maskedRepetitionPhase, Phase.Follows, true_and, true_implies]
  refine ⟨front_follows_over coin numberBits lagrange skip pinned packing S w.table links
    (fun s x => x + (closePads S drawn.h) s.index) _ _ ⟨zc, lc, rc, oc⟩ ⟨zc', lc', rc', oc'⟩, fun e => ?_⟩
  simp only [Prod.mk.injEq] at e
  obtain ⟨rfl, rfl, rfl⟩ := e
  refine ⟨hiddenOpening_follows ω node leaf low saltBits packing.pack packing.bit coin numberBits digest digestBits S w
      cm bl rep
    _ _ ⟨oc, pr⟩ ⟨oc', pr'⟩ fit.1 fit'.1, fun e => ?_⟩
  obtain ⟨rfl, rfl⟩ := HiddenCoins.mk.inj e
  exact inner_follows coin numberBits digest digestBits packing node leaf tauLeaf point low _ _ _ _ ic ic' fit.2.1
      fit'.2.1

open Verity.Security
variable {Op : Nat → Type} {Blind : Type} {width : Nat} (D : CircuitDescription Op) (commit : Commitment Blind width)
  (constraints : DecidedStatement D commit → Constraints)
  (encode : (s : DecidedStatement D commit) → Opening D (Blind := Blind) → Table (constraints s))
  (slot : DecidedStatement D commit → MaskSlot)

local notation "answer" => maskedResponse (Digest := Digest) D commit constraints encode slot lagrange skip pinned packing ω
  padding node leaf tauLeaf saltBits point low

theorem maskedResponse_shaped (s : DecidedStatement D commit) (a : Opening D (Blind := Blind))
    (tape : MaskedTape E (constraints s)) (c : MaskedSessionCoins E (constraints s)) (fit : c.Fit) :
    (answer s a tape c).1.first.covered.opening.Shaped (constraints s).m ∧
      (answer s a tape c).1.second.covered.opening.Shaped (constraints s).m :=
  ⟨(HiddenResponse.shaped_over _ _ _).mpr (hiddenOpening_shaped ω node leaf low saltBits _ _ _ _ _ _ _ _ _ fit.1.1),
    (HiddenResponse.shaped_over _ _ _).mpr (hiddenOpening_shaped ω node leaf low saltBits _ _ _ _ _ _ _ _ _ fit.2.1)⟩

theorem length_maskedSessionMessages (s : DecidedStatement D commit) (a : Opening D (Blind := Blind))
    (tape : MaskedTape E (constraints s)) (c : MaskedSessionCoins E (constraints s)) (fit : c.Fit) :
    (maskedSessionMessages coin numberBits digest digestBits (constraints s) (answer s a tape c).1).length =
      sendCount (maskedSessionTurns (constraints s) numberBits) :=
  Phase.length_messages (maskedSessionPhase coin numberBits digest digestBits (constraints s)) _
    ((maskedSessionPhase_shaped ..).mpr (maskedResponse_shaped _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ s a tape c fit))

/-- **The masked session's answer agrees**: its cap reads no coin; its first repetition once the link points are the
same; its second once the first's coins are; what both owe once every coin is. -/
theorem maskedSession_agrees (long : ∀ e, (coin.encode e).length = numberBits)
    (back : ∀ e, coin.decode (coin.encode e) = some e) (s : DecidedStatement D commit) (a : Opening D (Blind := Blind))
    (tape : MaskedTape E (constraints s)) (c c' : MaskedSessionCoins E (constraints s)) (fit : c.Fit) (fit' : c'.Fit) :
    Agrees (maskedSessionTurns (constraints s) numberBits) (maskedSessionDraws coin numberBits c)
      (maskedSessionDraws coin numberBits c')
      (maskedSessionMessages coin numberBits digest digestBits (constraints s) (answer s a tape c).1)
      (maskedSessionMessages coin numberBits digest digestBits (constraints s) (answer s a tape c').1) := by
  refine Phase.agrees (maskedSessionPhase coin numberBits digest digestBits (constraints s))
    (maskedSessionPhase_backs coin numberBits digest digestBits long back False nofun _)
    ((maskedSessionPhase_fits ..).mpr fit) ((maskedSessionPhase_fits ..).mpr fit')
    ((maskedSessionPhase_shaped ..).mpr (maskedResponse_shaped _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ s a tape c fit))
    ((maskedSessionPhase_shaped ..).mpr (maskedResponse_shaped _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ s a tape c' fit')) ?_
  obtain ⟨points, first, second⟩ := c
  obtain ⟨points', first', second'⟩ := c'
  simp only [maskedResponse, maskedSessionPhase, twicePhase, Phase.Follows, true_and, true_implies]
  rintro rfl
  refine ⟨maskedRepetition_follows coin numberBits digest digestBits lagrange skip pinned packing ω node leaf tauLeaf
      saltBits
    point low _ _ _ _ _ _ _ first first' fit.1 fit'.1, fun e => ?_⟩
  subst e
  refine ⟨maskedRepetition_follows coin numberBits digest digestBits lagrange skip pinned packing ω node leaf tauLeaf
      saltBits
    point low _ _ _ _ _ _ _ second second' fit.2 fit'.2, fun e => ?_⟩
  subst e
  exact ⟨rfl, rfl⟩

end session

end Constructions.FlockTyped
