import Proofs.Constructions.FlockTyped.OpeningCausal
import Proofs.Constructions.FlockTyped.FrontCausal

/-! **The honest session's messages are fixed by the coins before them** (`session_causal`): the cap reads no coin; a
repetition's first three phases agree (`front_agrees`), and once their coins are the same so is the batched claim the
opening is about (`opening_agrees`); the second repetition once the link points and the first's coins are the same;
the openings once every coin is. -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Rounds

section counts
variable {E Digest : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] [Inhabited Digest]
  (coin : Codec E) (numberBits : Nat) (digest : Codec Digest) (digestBits : Nat)
  (long : ∀ e, (coin.encode e).length = numberBits) (back : ∀ e, coin.decode (coin.encode e) = some e)
  (ω : Nat → E) (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest) (low : E → Nat)
  (saltBits : Nat) (pack : Word → E) (unpack : E → Word)

omit [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] [Inhabited Digest] in
theorem length_frontMessages (S : Constraints) (z : ZerocheckResponse E S) (l : LincheckResponse E S)
    (rs : RingSwitchResponse E S) (bits : Nat) :
    (frontMessages coin numberBits S z l rs).length = sendCount (frontTurns S bits) := by
  simp only [frontMessages, frontTurns, List.length_append, List.length_cons, List.length_nil, List.length_ofFn,
    sendCount_append, sendCount_rounds, sendCount_send, sendCount_draw, show sendCount [] = 0 from rfl]
  omega

omit [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] [Inhabited Digest] in
theorem length_frontDraws (S : Constraints) (c : RepetitionCoins E S) (bits : Nat) :
    (frontDraws coin numberBits c).length = drawCount (frontTurns S bits) := by
  simp only [frontDraws, frontTurns, List.length_append, List.length_cons, List.length_nil, List.length_ofFn,
    drawCount_append, drawCount_rounds, drawCount_send, drawCount_draw, show drawCount [] = 0 from rfl]

include long back in
theorem length_openingMessages (S : Constraints) (w : Witness S) (b : Batched E E S) (c : OpeningCoins E)
    (fit : c.Fit S) :
    (openingMessages coin numberBits digest digestBits S.m (opening ω node leaf low saltBits pack unpack S w b c).2).length =
      sendCount (openingTurns S.m numberBits) := by
  obtain ⟨nf, fits⟩ := foldFits_of_fit S c fit
  have R3 := levelsAt_ge S.m
  have lanesLast : lanesAt S.m (levelsAt S.m - 1) = 4 := by
    simp only [lanesAt, levelAt]; split <;> omega
  have fr : c.rounds.length = 4 := fit.2.2.2.1
  have lv := (levels_agree ω node leaf low saltBits unpack coin numberBits digest digestBits long back S.m numberBits
    (schedule S.m) w.tape (levelsAt S.m - 1) c.folds c.folds 0 (firstFront S (packed pack w) b c).1
    (commit ω node leaf unpack ((schedule S.m).getD 0 ⟨0, 0, 0, 0⟩) (packed pack w)
      (saltsAt saltBits (schedule S.m) w.tape 0)).1 nf nf fits fits).2.2
  rw [opening_view]
  simp only [openingMessages, openingTurns, levelsFrom_eq, length_schedule, List.range_eq_range', List.length_append,
    sendCount_append, List.length_cons, List.length_nil, List.length_map, List.length_take, Front.length_rounds, fr,
    sendCount_laneTurns, lanesLast, lastTurns, sendCount_send, sendCount_draw, show sendCount [] = 0 from rfl]
  rw [lv]
  omega

end counts

section session
variable {E Digest : Type} (coin : Codec E) (numberBits : Nat) (digest : Codec Digest) (digestBits : Nat)
  {Op : Nat → Type} {Blind : Type} {width : Nat} (D : CircuitDescription Op) (commit : Commitment Blind width)
  (constraints : CircuitStatement D commit → Constraints)
  (encode : (s : CircuitStatement D commit) → Opening D (Blind := Blind) → Table (constraints s))
  [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] [Inhabited Digest]
  (lagrange : E → Fin 64 → E) (skip : SkipDomain E) (pinned : Fin 7 → E) (packing : Packing E)
  (ω : Nat → E) (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest) (saltBits : Nat)
  (low : E → Nat)
  (long : ∀ e, (coin.encode e).length = numberBits) (back : ∀ e, coin.decode (coin.encode e) = some e)

local notation "rep" => repetition lagrange skip pinned packing ω node leaf saltBits low

/-- A repetition's response, phase by phase. -/
theorem repetition_view (S : Constraints) (w : Witness S) (links : Fin (2 * S.regions.length) → Claim E E S)
    (c : RepetitionCoins E S) :
    (rep S w links c).2 =
      let ev := zerocheck lagrange skip pinned S w.table c.zerocheck
      let ab := lincheck lagrange S w.table ev.1 c.lincheck
      let sw := ringSwitch packing S w.table (gather ab.1 (ev.1.cClaim lagrange) links) c.ringSwitch
      ⟨ev.2, ab.2, sw.2, (opening ω node leaf low saltBits packing.pack packing.bit S w sw.1 c.opening).2⟩ :=
  rfl

include long back

/-- **A repetition agrees**: its first three phases, then its opening, about the batched claim they leave. -/
theorem repetition_agrees (S : Constraints) (w : Witness S) (links : Fin (2 * S.regions.length) → Claim E E S)
    (c c' : RepetitionCoins E S) (fit : c.opening.Fit S) (fit' : c'.opening.Fit S) :
    Agrees (repetitionTurns S numberBits) (repetitionDraws coin numberBits c) (repetitionDraws coin numberBits c')
      (repetitionMessages coin numberBits digest digestBits S (rep S w links c).2)
      (repetitionMessages coin numberBits digest digestBits S (rep S w links c').2) := by
  rw [repetition_view, repetition_view]
  simp only [repetitionMessages, repetitionTurns, repetitionDraws]
  refine agrees_append (length_frontDraws coin numberBits S c numberBits)
    (length_frontDraws coin numberBits S c' numberBits)
    (length_frontMessages coin numberBits S _ _ _ numberBits) (length_frontMessages coin numberBits S _ _ _ numberBits)
    (front_agrees coin numberBits long back lagrange skip pinned packing S w.table links c c') fun e => ?_
  obtain ⟨zc, lc, rc, oc⟩ := c
  obtain ⟨zc', lc', rc', oc'⟩ := c'
  have h := Reads.inj (reads_front coin numberBits long back S ⟨zc, lc, rc, oc⟩)
    (reads_front coin numberBits long back S ⟨zc', lc', rc', oc'⟩) (congrArg List.flatten e)
  simp only [Prod.mk.injEq] at h
  obtain ⟨rfl, rfl, rfl⟩ := h
  exact opening_agrees ω node leaf low saltBits packing.pack packing.bit coin numberBits digest digestBits long back S w
    _ oc oc' fit fit'

omit long back in
theorem length_repetitionMessages (S : Constraints) (w : Witness S) (links : Fin (2 * S.regions.length) → Claim E E S)
    (c : RepetitionCoins E S) (fit : c.opening.Fit S) (hl : ∀ e, (coin.encode e).length = numberBits)
    (hb : ∀ e, coin.decode (coin.encode e) = some e) :
    (repetitionMessages coin numberBits digest digestBits S (rep S w links c).2).length =
      sendCount (repetitionTurns S numberBits) := by
  rw [repetition_view]
  simp only [repetitionMessages, repetitionTurns, List.length_append, sendCount_append,
    length_frontMessages coin numberBits S _ _ _ numberBits,
    length_openingMessages coin numberBits digest digestBits hl hb ω node leaf low saltBits _ _ S w _ c.opening fit]

omit long back [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] [Inhabited Digest] in
theorem length_repetitionDraws (S : Constraints) (c : RepetitionCoins E S) (fit : c.opening.Fit S) :
    (repetitionDraws coin numberBits c).length = drawCount (repetitionTurns S numberBits) :=
  (drawCount_repetition coin numberBits S numberBits c fit).symm

local notation "sessionOf" => session (lagrange := lagrange) (skip := skip) (pinned := pinned) (packing := packing)
  (ω := ω) (node := node) (leaf := leaf) (saltBits := saltBits) (low := low) (D := D) (commit := commit)
  (constraints := constraints) (encode := encode)

/-- **The session agrees.** -/
theorem session_agrees (s : CircuitStatement D commit) (a : Opening D (Blind := Blind)) (tape : List Bool)
    (c c' : SessionCoins E (constraints s)) (fit : c.Fit) (fit' : c'.Fit) :
    Agrees (sessionTurns (constraints s) numberBits) (sessionDraws coin numberBits c) (sessionDraws coin numberBits c')
      (sessionMessages coin numberBits digest digestBits (constraints s) (sessionOf s a tape c))
      (sessionMessages coin numberBits digest digestBits (constraints s) (sessionOf s a tape c')) := by
  obtain ⟨points, first, second⟩ := c
  obtain ⟨points', first', second'⟩ := c'
  obtain ⟨f₁, f₂⟩ := fit
  obtain ⟨f₁', f₂'⟩ := fit'
  simp only [sessionMessages, sessionTurns, sessionDraws, List.append_assoc]
  refine agrees_append rfl rfl rfl rfl (agrees_send rfl (agrees_draw fun _ => agrees_nil _ _ _)) fun e => ?_
  simp only [List.cons.injEq, and_true] at e
  obtain rfl := Reads.inj (reads_next_vector _ (reads_next_vector _ (reads_number coin numberBits long back) _) 2 points)
    (reads_next_vector _ (reads_next_vector _ (reads_number coin numberBits long back) _) 2 points') e
  refine agrees_append (length_repetitionDraws coin numberBits _ first f₁)
    (length_repetitionDraws coin numberBits _ first' f₁')
    (length_repetitionMessages coin numberBits digest digestBits lagrange skip pinned packing ω node leaf saltBits low _
      _ _ first f₁ long back)
    (length_repetitionMessages coin numberBits digest digestBits lagrange skip pinned packing ω node leaf saltBits low _
      _ _ first' f₁' long back)
    (repetition_agrees coin numberBits digest digestBits lagrange skip pinned packing ω node leaf saltBits low long back
      _ _ _ first first' f₁ f₁') fun e => ?_
  obtain rfl := Reads.inj (reads_repetition coin numberBits long back _ first f₁)
    (reads_repetition coin numberBits long back _ first' f₁') (congrArg List.flatten e)
  rw [← List.append_nil (repetitionDraws coin numberBits second),
    ← List.append_nil (repetitionDraws coin numberBits second')]
  refine agrees_append (length_repetitionDraws coin numberBits _ second f₂)
    (length_repetitionDraws coin numberBits _ second' f₂')
    (length_repetitionMessages coin numberBits digest digestBits lagrange skip pinned packing ω node leaf saltBits low _
      _ _ second f₂ long back)
    (length_repetitionMessages coin numberBits digest digestBits lagrange skip pinned packing ω node leaf saltBits low _
      _ _ second' f₂' long back)
    (repetition_agrees coin numberBits digest digestBits lagrange skip pinned packing ω node leaf saltBits low long back
      _ _ _ second second' f₂ f₂') fun e => ?_
  obtain rfl := Reads.inj (reads_repetition coin numberBits long back _ second f₂)
    (reads_repetition coin numberBits long back _ second' f₂') (congrArg List.flatten e)
  exact agrees_rfl _ _ _ _

omit long back in
/-- **`SessionCausal`**, on codecs that write numbers of their width and read them back. -/
theorem session_causal : ∀ (s : CircuitStatement D commit) (a : Opening D (Blind := Blind)) (tape : List Bool),
    (∀ e, (coin.encode e).length = numberBits) → (∀ e, coin.decode (coin.encode e) = some e) →
    Causal (sessionTurns (constraints s) numberBits) (fun c => c.Fit) (sessionDraws coin numberBits) fun c =>
      sessionMessages coin numberBits digest digestBits (constraints s) (sessionOf s a tape c) :=
  fun s a tape long back => causal_of_agrees fun c c' fit fit' =>
    session_agrees coin numberBits digest digestBits D commit constraints encode lagrange skip pinned packing ω node leaf
      saltBits low long back s a tape c c' fit fit'

end session

end Constructions.FlockTyped
