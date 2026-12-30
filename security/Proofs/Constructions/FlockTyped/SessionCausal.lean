import Proofs.Constructions.FlockTyped.OpeningCausal
import Proofs.Constructions.FlockTyped.FrontCausal

/-! **The honest session's messages are fixed by the coins before them** (`session_causal`): the cap reads no coin; a
repetition's first three phases agree (`front_agrees`), and once their coins are the same so is the batched claim the
opening is about (`opening_agrees`); the second repetition once the link points and the first's coins are the same;
the openings once every coin is. -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Rounds

section session
variable {E Digest : Type} (coin : Codec E) (numberBits : Nat) (digest : Codec Digest) (digestBits : Nat)
  {Op : Nat → Type} {Blind : Type} {width : Nat} (D : CircuitDescription Op) (commit : Commitment Blind width)
  (constraints : DecidedStatement D commit → Constraints)
  (encode : (s : DecidedStatement D commit) → Opening D (Blind := Blind) → Table (constraints s))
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
      let f := honestFront lagrange skip pinned packing S w.table links c
      ⟨f.2.1, f.2.2.1, f.2.2.2, (opening ω node leaf low saltBits packing.pack packing.bit S w f.1.1 c.opening).2⟩ :=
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
    (c : RepetitionCoins E S) (fit : c.opening.Fit S) :
    (repetitionMessages coin numberBits digest digestBits S (rep S w links c).2).length =
      sendCount (repetitionTurns S numberBits) := by
  rw [repetition_view]
  simp only [repetitionMessages, repetitionTurns, List.length_append, sendCount_append,
    length_frontMessages coin numberBits S _ _ _ numberBits,
    length_openingMessages coin numberBits digest digestBits S.m _ (opening_shaped ω node leaf low saltBits _ _ S w _ _ fit)]

omit long back [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] [Inhabited Digest] in
theorem length_repetitionDraws (S : Constraints) (c : RepetitionCoins E S) (fit : c.opening.Fit S) :
    (repetitionDraws coin numberBits c).length = drawCount (repetitionTurns S numberBits) :=
  (drawCount_repetition coin numberBits S c fit).symm

local notation "sessionOf" => session (lagrange := lagrange) (skip := skip) (pinned := pinned) (packing := packing)
  (ω := ω) (node := node) (leaf := leaf) (saltBits := saltBits) (low := low) (D := D) (commit := commit)
  (constraints := constraints) (encode := encode)

/-- **The session agrees.** -/
theorem session_agrees (s : DecidedStatement D commit) (a : Opening D (Blind := Blind)) (tape : List Bool)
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
      _ _ first f₁)
    (length_repetitionMessages coin numberBits digest digestBits lagrange skip pinned packing ω node leaf saltBits low _
      _ _ first' f₁')
    (repetition_agrees coin numberBits digest digestBits lagrange skip pinned packing ω node leaf saltBits low long back
      _ _ _ first first' f₁ f₁') fun e => ?_
  obtain rfl := Reads.inj (reads_repetition coin numberBits long back _ first f₁)
    (reads_repetition coin numberBits long back _ first' f₁') (congrArg List.flatten e)
  rw [← List.append_nil (repetitionDraws coin numberBits second),
    ← List.append_nil (repetitionDraws coin numberBits second')]
  refine agrees_append (length_repetitionDraws coin numberBits _ second f₂)
    (length_repetitionDraws coin numberBits _ second' f₂')
    (length_repetitionMessages coin numberBits digest digestBits lagrange skip pinned packing ω node leaf saltBits low _
      _ _ second f₂)
    (length_repetitionMessages coin numberBits digest digestBits lagrange skip pinned packing ω node leaf saltBits low _
      _ _ second' f₂')
    (repetition_agrees coin numberBits digest digestBits lagrange skip pinned packing ω node leaf saltBits low long back
      _ _ _ second second' f₂ f₂') fun e => ?_
  obtain rfl := Reads.inj (reads_repetition coin numberBits long back _ second f₂)
    (reads_repetition coin numberBits long back _ second' f₂') (congrArg List.flatten e)
  exact agrees_rfl _ _ _ _

omit long back in
/-- **`SessionCausal`**, on codecs that write numbers of their width and read them back. -/
theorem session_causal : SessionCausal (coin := coin) (numberBits := numberBits) (digest := digest)
    (digestBits := digestBits) (D := D) (commit := commit) (constraints := constraints) (encode := encode)
    (lagrange := lagrange) (skip := skip) (pinned := pinned) (packing := packing) (ω := ω) (node := node) (leaf := leaf)
    (saltBits := saltBits) (low := low) :=
  fun s a tape long back => causal_of_agrees fun c c' fit fit' =>
    session_agrees coin numberBits digest digestBits D commit constraints encode lagrange skip pinned packing ω node leaf
      saltBits low long back s a tape c c' fit fit'

end session

end Constructions.FlockTyped
