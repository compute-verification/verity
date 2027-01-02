module

public import Proofs.Constructions.FlockTyped.PhaseStrategy
public import Proofs.Constructions.FlockTyped.MaskedConversationLaw

/-! The challenge order of the masked verifier against any prover. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Rounds Rounds.Execution Common

variable {F Digest : Type} (coin : Codec F) (bits : ℕ) (digest : Codec Digest) (width : ℕ)

/-- On successful parsing, the causal completion of the session agrees
with the actual response. Nothing is assumed of the prover. -/
theorem masked_sent_reads {Op : Nat → Type} {Blind : Type} {w : Nat} (D : CircuitDescription Op)
    (commit : Commitment Blind w) (constraints : DecidedStatement D commit → Constraints)
    (s : DecidedStatement D commit) (σ : Strategy) (c : MaskedSessionCoins F (constraints s))
    (d r : MaskedSessionResponse Digest F (constraints s))
    (shape : (maskedSessionPhase coin bits digest width (constraints s)).Shaped d)
    (ok : maskedRunResponse coin bits digest width D commit constraints s σ c = some r) :
    (maskedSessionPhase coin bits digest width (constraints s)).sent d σ c = r :=
  Phase.sent_reads _ d σ shape c r ok

/-- Exactly the arguments allowed by the algebraic bound. Each send may
depend on all earlier challenges. The column queries come after Y. -/
theorem inner_choices [Zero F]
    (run : F → (Fin 10 → F) → F → (Fin innerQueries → F) → InnerResponse F Digest)
    (order : ∀ ε γ β q ε' γ' β' q', (innerPhase coin bits digest width).Follows
      ⟨ε, List.ofFn γ, β, List.ofFn q⟩ ⟨ε', List.ofFn γ', β', List.ofFn q'⟩
      (run ε γ β q) (run ε' γ' β' q')) :
    ∃ (repeated : F) (ρ σ : F → F) (sealAt : F → (Fin 10 → F) → Digest)
      (response : F → (Fin 10 → F) → F → List F),
      ∀ ε γ β q, run ε γ β q = ⟨repeated, ρ ε, σ ε, sealAt ε γ, response ε γ β⟩ := by
  simp only [innerPhase, Phase.Follows, getD_ofFn, true_and, and_true, implies_true, true_implies] at order
  refine ⟨(run 0 0 0 0).c, fun ε => (run ε 0 0 0).ρ, fun ε => (run ε 0 0 0).σ,
    fun ε γ => (run ε γ 0 0).sealed, fun ε γ β => (run ε γ β 0).y, ?_⟩
  intro ε γ β q
  have first := (order ε γ β q 0 0 0 0).1
  have pair := ((order ε γ β q ε 0 0 0).2 rfl).1
  have fixed := (((order ε γ β q ε γ 0 0).2 rfl).2 rfl).1
  have last := (((order ε γ β q ε γ β 0).2 rfl).2 rfl).2 rfl
  obtain ⟨left, right⟩ := Prod.mk.inj pair
  simp only [← first, ← left, ← right, ← fixed, ← last]

variable {S : Constraints}

/-- The first cap is fixed before both link points. Later failures
to send a well-formed reply cannot affect it. -/
theorem masked_root_fixed (σ : Strategy) (d : MaskedSessionResponse Digest F S) (a b : MaskedSessionCoins F S)
    (fa : a.Fit) (fb : b.Fit) :
    let run := (maskedSessionPhase coin bits digest width S).sent d σ
    (run a).root = (run b).root := by
  have order := (maskedSessionPhase coin bits digest width S).sent_follows d σ
    ((maskedSessionPhase_fits coin bits digest width S _).mpr fa)
    ((maskedSessionPhase_fits coin bits digest width S _).mpr fb)
  simp only [maskedSessionPhase, twicePhase, Phase.Follows, true_implies, true_and] at order
  exact order.1

/-- Any prover obeys the order in both repetitions. Comparing second
repetitions requires fixing the first repetition's challenges. -/
theorem masked_sent_order (σ : Strategy) (d : MaskedSessionResponse Digest F S)
    (c c' : MaskedSessionCoins F S) (fit : c.Fit) (fit' : c'.Fit) (points : c.points = c'.points) :
    let run := (maskedSessionPhase coin bits digest width S).sent d σ
    let p := maskedRepetitionPhase coin bits digest width S
    (run c).root = (run c').root ∧
    p.Follows c.first c'.first (run c).first (run c').first ∧
    (c.first = c'.first → p.Follows c.second c'.second (run c).second (run c').second) := by
  intro run p
  have both := (maskedSessionPhase coin bits digest width S).sent_follows d σ
    ((maskedSessionPhase_fits coin bits digest width S _).mpr fit) ((maskedSessionPhase_fits coin bits digest width S _).mpr fit')
  simp only [maskedSessionPhase, twicePhase, Phase.Follows, true_implies, true_and] at both
  exact ⟨both.1, (both.2 points).1, fun eq => ((both.2 points).2 eq).1⟩

/-- Fix the repetition's earlier challenges. The inner proof starts
after the pad root, the covered front and the hidden opening. -/
theorem masked_inner_order (c c' : MaskedCoins F S) (r r' : MaskedResponse Digest F S)
    (plain : c.plain = c'.plain) (pair : c.pair = c'.pair)
    (follows : (maskedRepetitionPhase coin bits digest width S).Follows c c' r r') :
    r.pads = r'.pads ∧ (innerPhase coin bits digest width).Follows c.inner c'.inner r.inner r'.inner := by
  simp only [maskedRepetitionPhase, Phase.Follows, true_implies, MaskedCoins.opening, plain, pair] at follows
  exact ⟨follows.1, follows.2.2.2⟩

/-- Fixing the earlier challenges fixes the covered messages. In
particular the prover cannot choose them after seeing ε or β. -/
theorem covered_fixed (c c' : MaskedCoins F S) (r r' : MaskedResponse Digest F S)
    (plain : c.plain = c'.plain) (pair : c.pair = c'.pair) (fit : c.Fit)
    (shape : r.covered.opening.Shaped S.m) (shape' : r'.covered.opening.Shaped S.m)
    (follows : (maskedRepetitionPhase coin bits digest width S).Follows c c' r r') :
    r.covered = r'.covered := by
  simp only [maskedRepetitionPhase, Phase.Follows, true_implies, MaskedCoins.opening, ← plain, ← pair] at follows
  have front := (frontPhase coin bits S).follows_self (front_fits coin bits _) (front_shaped coin bits _)
    (front_shaped coin bits _) follows.2.1
  have opening := (hiddenOpeningPhase coin bits digest width S.m).follows_self
    ((hiddenOpeningPhase_fits coin bits digest width S c.opening).mpr fit.1)
    ((hiddenOpeningPhase_shaped coin bits digest width S.m _).mpr shape)
    ((hiddenOpeningPhase_shaped coin bits digest width S.m _).mpr shape') follows.2.2.1
  exact congrArg₂ (fun a b => (⟨a.1, a.2.1, a.2.2, b⟩ : MaskedMessages Digest F F S)) front opening

private theorem repetition_choices [Zero F] (run : MaskedCoins F S → MaskedResponse Digest F S)
    (order : ∀ c c' : MaskedCoins F S, c.Fit → c'.Fit →
      (maskedRepetitionPhase coin bits digest width S).Follows c c' (run c) (run c'))
    (shaped : ∀ c, (run c).covered.opening.Shaped S.m)
    (reference : MaskedCoins F S) (fit : reference.Fit)
    (plain : RepetitionCoins F S) (pair : Wide F × Wide F)
    (sizes : plain.opening.FitAt (hiddenSchedule S.m) S) :
    let atDraw := fun ε (γ : Fin 10 → F) β (q : Fin innerQueries → F) =>
      run ⟨plain, pair, ε, List.ofFn γ, β, List.ofFn q⟩
    ∃ (covered : MaskedMessages Digest F F S) (repeated : F)
      (ρ ξ : F → F) (sealAt : F → (Fin 10 → F) → Digest) (response : F → (Fin 10 → F) → F → List F),
      ∀ ε γ β q, atDraw ε γ β q =
        ⟨(run reference).pads, covered, repeated, ρ ε, ξ ε, sealAt ε γ, response ε γ β⟩ := by
  intro atDraw
  let coins := fun ε (γ : Fin 10 → F) β (q : Fin innerQueries → F) =>
    (⟨plain, pair, ε, List.ofFn γ, β, List.ofFn q⟩ : MaskedCoins F S)
  have fc : ∀ ε γ β q, (coins ε γ β q).Fit := fun _ _ _ _ => ⟨sizes, List.length_ofFn, List.length_ofFn⟩
  obtain ⟨repeated, ρ, ξ, sealAt, response, eq⟩ := inner_choices coin bits digest width
    (fun ε γ β q => (atDraw ε γ β q).inner) fun ε γ β q ε' γ' β' q' =>
      (masked_inner_order coin bits digest width (coins ε γ β q) (coins ε' γ' β' q') _ _ rfl rfl
        (order _ _ (fc ε γ β q) (fc ε' γ' β' q'))).2
  refine ⟨(atDraw 0 0 0 0).covered, repeated, ρ, ξ, sealAt, response, ?_⟩
  intro ε γ β q
  have same := order _ _ (fc ε γ β q) (fc 0 0 0 0)
  have pads : (atDraw ε γ β q).pads = (run reference).pads :=
    (order _ _ (fc ε γ β q) fit).1
  have covered := covered_fixed coin bits digest width (coins ε γ β q) (coins 0 0 0 0) _ _ rfl rfl (fc ε γ β q)
    (shaped _) (shaped _) same
  exact congrArg₂ (fun p m => (⟨p, m.1, m.2⟩ : MaskedResponse Digest F S))
    pads (congrArg₂ Prod.mk covered (eq ε γ β q))

/-- Fix the rest of a session. In either repetition and for any prover,
the completed response factors in precisely the order used by inner_bound.
The pad root is read on a single reference draw independent of plain
and pair. Final openings are free to depend on the entire session. -/
theorem masked_inner_choices [Zero F] (σ : Strategy) (d : MaskedSessionResponse Digest F S)
    (shape : (maskedSessionPhase coin bits digest width S).Shaped d)
    (points : LinkPoints F S) (second : Bool) (other : MaskedCoins F S) (fit : other.Fit)
    (plain : RepetitionCoins F S) (pair : Wide F × Wide F)
    (sizes : plain.opening.FitAt (hiddenSchedule S.m) S) :
    let phase := maskedSessionPhase coin bits digest width S
    let run := fun c : MaskedCoins F S =>
      if second then (phase.sent d σ ⟨points, other, c⟩).second else (phase.sent d σ ⟨points, c, other⟩).first
    let atDraw := fun ε (γ : Fin 10 → F) β (q : Fin innerQueries → F) =>
      run ⟨plain, pair, ε, List.ofFn γ, β, List.ofFn q⟩
    ∃ (covered : MaskedMessages Digest F F S) (repeated : F)
      (ρ ξ : F → F) (sealAt : F → (Fin 10 → F) → Digest) (response : F → (Fin 10 → F) → F → List F),
      ∀ ε γ β q, atDraw ε γ β q =
        ⟨(run other).pads, covered, repeated, ρ ε, ξ ε, sealAt ε γ, response ε γ β⟩ := by
  intro phase run
  have order : ∀ c c' : MaskedCoins F S, c.Fit → c'.Fit →
      (maskedRepetitionPhase coin bits digest width S).Follows c c' (run c) (run c') := by
    intro c c' fc fc'
    dsimp only [run]
    cases second
    · exact (masked_sent_order coin bits digest width σ d ⟨points, c, other⟩ ⟨points, c', other⟩
        ⟨fc, fit⟩ ⟨fc', fit⟩ rfl).2.1
    · exact (masked_sent_order coin bits digest width σ d ⟨points, other, c⟩ ⟨points, other, c'⟩
        ⟨fit, fc⟩ ⟨fit, fc'⟩ rfl).2.2 rfl
  have shaped : ∀ c, (run c).covered.opening.Shaped S.m := by
    have both := fun c : MaskedSessionCoins F S => (maskedSessionPhase_shaped coin bits digest width S _).mp
      (phase.fill_shaped d (fun k => ((recordTurns phase.turns σ (phase.draws c))[sendAt phase.turns k]?).join) shape)
    intro c
    dsimp only [run]
    cases second
    · exact (both ⟨points, c, other⟩).1
    · exact (both ⟨points, other, c⟩).2
  exact repetition_choices coin bits digest width run order shaped other fit plain pair sizes

end Constructions.FlockTyped
