module

public import Proofs.Constructions.FlockTyped.SaltUse

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Rounds
variable {E Digest : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] [DecidableEq E]
  [Inhabited Digest] (coin : Codec E) (numberBits : Nat) (digest : Codec Digest) (digestBits : Nat)
  (lagrange : E → Fin 64 → E) (skip : SkipDomain E) (pinned : Fin 7 → E) (packing : Packing E) (ω : Nat → E)
  (padding : E) (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest)
  (tauLeaf : Word → List Bool → Digest) (saltBits : Nat) (point : Nat → E) (low : E → Nat)

private theorem repetition_seal (S : Constraints) (w : Witness S) (cm : Committed Digest) (bl : Blinds E) (rep : Nat)
    (links : Fin (2 * S.regions.length) → Claim E E S) (p : Pads E (padCount S)) (c c' : MaskedCoins E S)
    (fit : c.Fit) (fit' : c'.Fit) (root : Digest) (commitWord : Word → Digest) :
    let run := fun k =>
      let a := (maskedRepetitionResponse lagrange skip pinned packing ω node leaf tauLeaf saltBits point low S
        w cm bl rep links p k).1
      a.2.withCommitments root (commitWord (packing.bit a.1.inner.τ))
    (maskedRepetitionPhase coin numberBits digest digestBits S).Follows c c' (run c) (run c') := by
  have h := maskedRepetition_follows coin numberBits digest digestBits lagrange skip pinned packing ω node leaf
    (fun t _ => commitWord t) saltBits point low S w cm bl rep links p c c' fit fit'
  simp only [maskedRepetitionPhase, Phase.Follows, MaskedResponse.withCommitments, true_and, true_implies] at h ⊢
  exact h.2

open Verity.Security
variable {Op : Nat → Type} {Blind : Type} {width : Nat} (D : CircuitDescription Op) (commit : Commitment Blind width)
  (constraints : DecidedStatement D commit → Constraints)
  (encode : (s : DecidedStatement D commit) → Opening D (Blind := Blind) → Table (constraints s))
  (slot : DecidedStatement D commit → MaskSlot)

local notation "answer" => maskedResponse (Digest := Digest) D commit constraints encode slot lagrange skip pinned packing ω
  padding node leaf tauLeaf saltBits point low

/-- The cap and both pad roots can be fixed independently of the challenges.
Each scalar commitment can be any function of the corresponding word. -/
theorem sealed_agrees (long : ∀ e, (coin.encode e).length = numberBits)
    (back : ∀ e, coin.decode (coin.encode e) = some e) (s : DecidedStatement D commit) (a : Opening D (Blind := Blind))
    (tape : MaskedTape E (constraints s)) (c c' : MaskedSessionCoins E (constraints s)) (fit : c.Fit) (fit' : c'.Fit)
    (roots : List Digest × (Fin 2 → Digest)) (commitWord : Fin 2 → Word → Digest) :
    let msgs := fun k =>
      let x := (answer s a tape k).1
      maskedSessionMessages coin numberBits digest digestBits (constraints s)
        (x.withCommitments (roots, fun j => commitWord j (scalarWords packing x j)))
    Agrees (maskedSessionTurns (constraints s) numberBits) (maskedSessionDraws coin numberBits c)
      (maskedSessionDraws coin numberBits c') (msgs c) (msgs c') := by
  intro msgs
  unfold msgs maskedSessionMessages
  refine Phase.agrees (maskedSessionPhase coin numberBits digest digestBits (constraints s))
    (maskedSessionPhase_backs coin numberBits digest digestBits long back False nofun _)
    ((maskedSessionPhase_fits ..).mpr fit) ((maskedSessionPhase_fits ..).mpr fit')
    ((maskedSessionPhase_shaped ..).mpr (maskedResponse_shaped lagrange skip pinned packing ω padding node leaf
      tauLeaf saltBits point low D commit constraints encode slot s a tape c fit))
    ((maskedSessionPhase_shaped ..).mpr (maskedResponse_shaped lagrange skip pinned packing ω padding node leaf
      tauLeaf saltBits point low D commit constraints encode slot s a tape c' fit')) ?_
  obtain ⟨points, first, second⟩ := c
  obtain ⟨points', first', second'⟩ := c'
  simp only [maskedResponse, maskedSessionPhase, twicePhase, Phase.Follows, true_and, true_implies,
    MaskedSessionResponse.withCommitments, scalarWords, show (1 : Fin 2) ≠ 0 by decide, ↓reduceIte]
  rintro rfl
  refine ⟨repetition_seal coin numberBits digest digestBits lagrange skip pinned packing ω node leaf tauLeaf
    saltBits point low _ _ _ _ _ _ _ first first' fit.1 fit'.1 (roots.2 0) (commitWord 0), fun e => ?_⟩
  subst e
  refine ⟨repetition_seal coin numberBits digest digestBits lagrange skip pinned packing ω node leaf tauLeaf
    saltBits point low _ _ _ _ _ _ _ second second' fit.2 fit'.2 (roots.2 1) (commitWord 1), fun e => ?_⟩
  subst e
  exact ⟨rfl, rfl⟩

end Constructions.FlockTyped
