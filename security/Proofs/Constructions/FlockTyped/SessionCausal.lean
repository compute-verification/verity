module

public import Proofs.Constructions.FlockTyped.OpeningCausal
public import Proofs.Constructions.FlockTyped.FrontCausal

/-! **The honest session's messages are fixed by the coins before them** (`session_causal`): the cap reads no coin; a
repetition's first three phases agree (`front_agrees`), and once their coins are the same so is the batched claim the
opening is about (`opening_agrees`); the second repetition once the link points and the first's coins are the same;
the openings once every coin is. -/

@[expose] public section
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

local notation "rep" => repetition lagrange skip pinned packing ω node leaf saltBits low

/-- A repetition's response, phase by phase. -/
theorem repetition_view (S : Constraints) (w : Witness S) (links : Fin (2 * S.regions.length) → Claim E E S)
    (c : RepetitionCoins E S) :
    (rep S w links c).2 =
      let f := honestFront lagrange skip pinned packing S w.table links c
      ⟨f.2.1, f.2.2.1, f.2.2.2, (opening ω node leaf low saltBits packing.pack packing.bit S w f.1.1 c.opening).2⟩ :=
  rfl

/-- **A repetition follows its coins**: its first three phases, then its opening, about the batched claim they leave. -/
theorem repetition_follows (S : Constraints) (w : Witness S) (links : Fin (2 * S.regions.length) → Claim E E S)
    (c c' : RepetitionCoins E S) (fit : c.opening.Fit S) (fit' : c'.opening.Fit S) :
    (repetitionPhase coin numberBits digest digestBits S).Follows c c' (rep S w links c).2 (rep S w links c').2 := by
  rw [repetition_view, repetition_view]
  obtain ⟨zc, lc, rc, oc⟩ := c
  obtain ⟨zc', lc', rc', oc'⟩ := c'
  refine ⟨front_follows coin numberBits lagrange skip pinned packing S w.table links ⟨zc, lc, rc, oc⟩ ⟨zc', lc', rc', oc'⟩,
    fun e => ?_⟩
  simp only [Prod.mk.injEq] at e
  obtain ⟨rfl, rfl, rfl⟩ := e
  exact opening_follows ω node leaf low saltBits packing.pack packing.bit coin numberBits digest digestBits S w _ oc oc' fit
    fit'

local notation "sessionOf" => session (lagrange := lagrange) (skip := skip) (pinned := pinned) (packing := packing)
  (ω := ω) (node := node) (leaf := leaf) (saltBits := saltBits) (low := low) (D := D) (commit := commit)
  (constraints := constraints) (encode := encode)

/-- **The session's openings have the schedule's shape**, at coins of the schedule's lengths. -/
theorem session_shaped (s : DecidedStatement D commit) (a : Opening D (Blind := Blind)) (tape : List Bool)
    (c : SessionCoins E (constraints s)) (fit : c.Fit) :
    (sessionPhase coin numberBits digest digestBits (constraints s)).Shaped (sessionOf s a tape c) := by
  rw [session_eq]
  exact (sessionPhase_shaped ..).mpr ⟨opening_shaped ω node leaf low saltBits packing.pack packing.bit _ _ _ _ fit.1,
    opening_shaped ω node leaf low saltBits packing.pack packing.bit _ _ _ _ fit.2⟩

/-- **The session agrees.** -/
theorem session_agrees (long : ∀ e, (coin.encode e).length = numberBits)
    (back : ∀ e, coin.decode (coin.encode e) = some e) (s : DecidedStatement D commit) (a : Opening D (Blind := Blind))
    (tape : List Bool) (c c' : SessionCoins E (constraints s)) (fit : c.Fit) (fit' : c'.Fit) :
    Agrees (sessionTurns (constraints s) numberBits) (sessionDraws coin numberBits c) (sessionDraws coin numberBits c')
      (sessionMessages coin numberBits digest digestBits (constraints s) (sessionOf s a tape c))
      (sessionMessages coin numberBits digest digestBits (constraints s) (sessionOf s a tape c')) := by
  refine Phase.agrees (sessionPhase coin numberBits digest digestBits (constraints s))
    (sessionPhase_backs coin numberBits digest digestBits long back False nofun _)
    ((sessionPhase_fits ..).mpr fit) ((sessionPhase_fits ..).mpr fit')
    (session_shaped coin numberBits digest digestBits D commit constraints encode lagrange skip pinned packing ω node leaf
      saltBits low s a tape c fit)
    (session_shaped coin numberBits digest digestBits D commit constraints encode lagrange skip pinned packing ω node leaf
      saltBits low s a tape c' fit') ?_
  obtain ⟨points, first, second⟩ := c
  obtain ⟨points', first', second'⟩ := c'
  simp only [session_eq, sessionPhase, twicePhase, Phase.Follows, true_and, true_implies]
  rintro rfl
  refine ⟨repetition_follows coin numberBits digest digestBits lagrange skip pinned packing ω node leaf saltBits low _ _ _
    first first' fit.1 fit'.1, fun e => ?_⟩
  subst e
  refine ⟨repetition_follows coin numberBits digest digestBits lagrange skip pinned packing ω node leaf saltBits low _ _ _
    second second' fit.2 fit'.2, fun e => ?_⟩
  subst e
  exact ⟨rfl, rfl⟩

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
