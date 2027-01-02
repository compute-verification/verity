module

public import Proofs.Constructions.FlockTyped.Framing
public import Proofs.Constructions.FlockTyped.PhaseLaw
public import constructions.FlockTyped.MaskedConversation

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Rounds

namespace Draws

def Exact {α : Type} (r : Draws α) (w : Nat) : Prop := Format.Suffix r (Frame.skipFixed w)

variable {α β γ : Type} {i j : Nat} {r : Draws α} {s : Draws β}

theorem exact_pure (x : α) : Exact (pure x) 0 := by
  intro m
  simp [Frame.skipFixed, pure, StateT.pure]

theorem Exact.join (hr : Exact r i) (hs : Exact s j) (f : α → β → γ) :
    Exact (do pure (f (← r) (← s))) (i+j) := by
  intro m
  rw [← Format.chain_fixed]
  have h := Format.Suffix.join hr hs f m
  simp only [bind, StateT.bind, pure, StateT.pure]
  cases a : r m with
  | none => simpa [a, bind, Option.bind] using h
  | some pair =>
    obtain ⟨x,t⟩ := pair
    cases b : s t <;> simpa [a, b, bind, Option.bind] using h

theorem Exact.map (hr : Exact r i) (f : α → β) : Exact (do pure (f (← r))) i := by
  intro m
  rw [← hr m]
  simp only [bind, StateT.bind, pure, StateT.pure]
  cases r m <;> rfl

theorem Exact.all_iff (h : Exact r i) (m : Message) :
    (r.all m).isSome = true ↔ m.length = i := by
  have rest : (r.all m).isSome = true ↔ (r m).map Prod.snd = some [] := by
    unfold Draws.all
    cases r m with
    | none => simp
    | some x =>
      obtain ⟨_, t⟩ := x
      cases t <;> simp
  rw [rest, h m]
  unfold Frame.skipFixed
  split <;> simp [List.drop_eq_nil_iff] <;> omega

end Draws

namespace Phase

def ExactChallenges {R C : Type} : Phase R C → Prop
  | .send _ => True
  | .draw w f => Format.Suffix f.read (Frame.skipFixed w)
  | .append p q => p.ExactChallenges ∧ q.ExactChallenges
  | .each _ p | .via p .. => p.ExactChallenges
  | .list _ p => ∀ i, (p i).ExactChallenges

theorem challenges_exact {R C : Type} (p : Phase R C) (h : p.ExactChallenges) :
    Draws.Exact p.coins (drawWidths p.turns).sum := by
  induction p with
  | send => exact Draws.exact_pure ()
  | draw w f => simpa only [turns_draw, drawWidths, List.sum_cons, List.sum_nil, Nat.add_zero] using
      (show Draws.Exact (draw w f).coins w from h)
  | append p q a b =>
    rw [turns_append, drawWidths_append, List.sum_append]
    exact (a h.1).join (b h.2) Prod.mk
  | each n p a =>
    have one := a h
    clear h
    rw [coins, turns_each]
    induction n with
    | zero => exact Draws.exact_pure Fin.elim0
    | succ n ih =>
      rw [List.replicate_succ, List.flatten_cons, drawWidths_append, List.sum_append]
      exact one.join ih prepend
  | list is p a =>
    have one := fun i => a i (h i)
    rw [coins, turns_list]
    clear h
    induction is with
    | nil => rw [List.mapM_nil]; exact Draws.exact_pure []
    | cons i is ih =>
      rw [List.mapM_cons, List.flatMap_cons, drawWidths_append, List.sum_append]
      exact (one i).join ih List.cons
  | via p _ _ f _ _ _ a => exact (a h).map f

end Phase

section
variable {R C : Type} {draws : Draws C} {replies : Replies R}
  {bits : Nat} {tests : List Frame.Check}

/-- A single fixed-width challenge tape followed by the reply frames.
No assumption on the order of delivery is needed to validate the inputs. -/
def Frame.inputChecks (bits : Nat) (tests : List Frame.Check) : List Frame.Check :=
  Frame.checkWidth bits :: tests

theorem Replies.Checks.input_eq (x : replies.Checks tests) (h : draws.Exact bits) (drawn : Message) (ms : List Message) :
    Frame.validate (Frame.inputChecks bits tests) (drawn :: ms) =
      ((draws.all drawn).isSome && (replies.all ms).isSome) := by
  rw [Frame.inputChecks, Frame.validate_cons, Frame.validate_eq, ← x.all, Frame.checkWidth_eq _ _ _ (Nat.le_refl _)]
  have width := h.all_iff drawn
  apply Bool.eq_iff_iff.mpr
  simp only [Bool.and_eq_true, decide_eq_true_eq, width]

theorem Replies.Checks.decision_iff (x : replies.Checks tests) (h : draws.Exact bits)
    (drawn : Message) (ms : List Message) (body : Bool) (test : R → C → Bool) :
    (Frame.validate (Frame.inputChecks bits tests) (drawn :: ms) && body) =
      decideBy draws replies test drawn ms ↔
      ∀ r, replies.all ms = some r → ∀ c, draws.all drawn = some c → body = test r c := by
  rw [x.input_eq h, decideBy]
  cases draws.all drawn <;> cases replies.all ms <;> simp

open Verity.Circuit

/-- The continuation receives the same wires as the parser. Its behaviour
on malformed inputs is immaterial. -/
theorem Replies.Checks.program_iff (x : replies.Checks tests) (h : draws.Exact bits)
    (drawn : Message) (ms : List Message)
    (body : Program BoolGate (Frame.buffers ((drawn :: ms).map List.length)) (Shape.axis 1))
    (test : R → C → Bool) :
    Frame.runCheck (Program.guardThen
      (Frame.checkAll (Frame.inputChecks bits tests) ((drawn :: ms).map List.length)) body)
      (Frame.deliveries (drawn :: ms)) = decideBy draws replies test drawn ms ↔
      ∀ r, replies.all ms = some r → ∀ c, draws.all drawn = some c →
        body.run @BoolGate.eval id (Frame.deliveries (drawn :: ms)) 0 = test r c := by
  rw [Frame.runCheck_guardThen, Frame.runCheck_eq body]
  exact x.decision_iff h drawn ms _ test

def replayFields (draws : Draws C) (replies : Replies R) (test : R → C → Bool)
    (drawn : Message) (ms : List Message) : Bool :=
  (draws drawn).any fun c => (replies ms).any fun r => test r.1 c.1

def decideFramed (bits : Nat) (tests : List Frame.Check) (draws : Draws C) (replies : Replies R)
    (test : R → C → Bool) (drawn : Message) (ms : List Message) : Bool :=
  Frame.validate (Frame.inputChecks bits tests) (drawn :: ms) && replayFields draws replies test drawn ms

theorem decideFramed_eq (h : draws.Exact bits) (x : replies.Checks tests)
    {f g : R → C → Bool} {drawn : Message} {ms : List Message}
    (same : ∀ r, replies.all ms = some r → ∀ c, f r c = g r c) :
    decideFramed bits tests draws replies f drawn ms = decideBy draws replies g drawn ms := by
  apply (x.decision_iff h drawn ms _ g).mpr
  intro r hr c hc
  rw [← same r hr c]
  unfold Replies.all at hr
  unfold Draws.all at hc
  unfold replayFields
  split at hr <;> simp_all only [Option.some.injEq, reduceCtorEq]
  split at hc <;> simp_all

end

namespace Deployed
open Format (suffix_number Suffix)
local notation "num" => Format.number numberCodec 128

private theorem challengeVector (n : Nat) :
    Suffix ((num).vector n).read (Frame.skipFixed (n*128)) :=
  suffix_number.vector n

private theorem challengeWide :
    Suffix (num).wide.read (Frame.skipFixed (2*128)) :=
  (suffix_number.fixedPair suffix_number).map _ _

private theorem challengeFront (S : Constraints) :
    (frontPhase numberCodec 128 S).ExactChallenges := by
  simp only [frontPhase, zerocheckPhase, lincheckPhase, ringSwitchPhase, Phase.rounds,
    Phase.ExactChallenges, challengeVector, suffix_number, and_self]

private theorem challengeFold {D : Type} (d : Codec D) (size m l : Nat) :
    (foldPhase numberCodec 128 d size m l).ExactChallenges := by
  simp only [foldPhase, lanesPhase, closePhase, samplePhase, Phase.rounds, Phase.ExactChallenges,
    challengeVector, suffix_number, challengeWide, and_self]

private theorem challengeTwice {R C O : Type} (S : Constraints) (p : Phase R C) (f : Format O)
    (h : p.ExactChallenges) :
    (twicePhase numberCodec 128 digestCodec 512 S p f).ExactChallenges := by
  have links := (challengeVector (24 + S.blocksLog)).vector 2
  rw [← Nat.mul_assoc] at links
  simp only [twicePhase, Phase.ExactChallenges, h, links, and_self]

theorem session_exact (S : Constraints) :
    (sessionPhase numberCodec 128 digestCodec 512 S).ExactChallenges := by
  unfold sessionPhase
  rw [Phase.ExactChallenges]
  apply challengeTwice
  simp only [repetitionPhase, openingPhase, lastPhase, lanesPhase, Phase.rounds, Phase.ExactChallenges,
    challengeFront, challengeFold, challengeVector, suffix_number, challengeWide, forall_const, and_self]

theorem masked_session_exact (S : Constraints) :
    (maskedSessionPhase numberCodec 128 digestCodec 512 S).ExactChallenges := by
  unfold maskedSessionPhase
  rw [Phase.ExactChallenges]
  apply challengeTwice
  simp only [maskedRepetitionPhase, hiddenOpeningPhase, innerPhase, lastPhase, lanesPhase, closePhase,
    samplePhase, Phase.rounds, Phase.ExactChallenges, challengeFront, challengeFold,
    challengeVector, suffix_number, challengeWide, forall_const, and_self]

end Deployed
end Constructions.FlockTyped
