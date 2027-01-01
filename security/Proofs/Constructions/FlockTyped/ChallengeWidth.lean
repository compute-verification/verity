module

public import Proofs.Constructions.FlockTyped.OpeningFormat
public import Proofs.Constructions.FlockTyped.PhaseLaw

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

def readChallenges {R C : Type} (p : Phase R C) (m : Message) : Option C :=
  (Frame.readExact (drawWidths p.turns).sum m).bind fun bits => (p.coins bits).map Prod.fst

theorem readChallenges_eq {R C : Type} (p : Phase R C) (h : p.ExactChallenges) (m : Message) :
    p.readChallenges m = p.coins.all m := by
  rw [readChallenges, Frame.readExact_eq]
  have valid := (p.challenges_exact h).all_iff m
  split
  · rename_i len
    have someValue := valid.mpr len
    unfold Draws.all at someValue ⊢
    split at someValue <;> simp_all
  · rename_i len
    cases e : p.coins.all m with
    | none => rfl
    | some c => exact (len (valid.mp (by rw [e]; rfl))).elim

def readReplies {R C : Type} (p : Phase R C) (ms : List Message) : Option R :=
  if Frame.exactCount (sendCount p.turns) ms.length then (p.reply ms).map Prod.fst else none

theorem readReplies_eq {R C : Type} (p : Phase R C) (ms : List Message) :
    p.readReplies ms = p.reply.all ms := by
  rw [readReplies, Frame.exactCount_eq, Replies.all]
  cases h : p.reply ms with
  | none => simp
  | some pair =>
    obtain ⟨r, rest⟩ := pair
    obtain ⟨le, eq⟩ := p.takes _ _ _ h
    have len := congrArg List.length eq
    rw [List.length_drop] at len
    cases rest with
    | nil =>
      simp only [List.length_nil] at len
      simp [show ms.length = sendCount p.turns by omega]
    | cons x xs =>
      rw [List.length_cons] at len
      simp [show ms.length ≠ sendCount p.turns by omega]

end Phase

def decideFramed {R C : Type} (p : Phase R C) (test : R → C → Bool)
    (drawn : Message) (ms : List Message) : Bool :=
  (p.readChallenges drawn).any fun c => (p.readReplies ms).any fun r => test r c

theorem decideFramed_eq {R C : Type} {p : Phase R C} (h : p.ExactChallenges)
    {f g : R → C → Bool} {drawn : Message} {ms : List Message}
    (same : ∀ r, p.reply.all ms = some r → ∀ c, f r c = g r c) :
    decideFramed p f drawn ms = decideBy p.coins p.reply g drawn ms := by
  rw [decideFramed, p.readChallenges_eq h, p.readReplies_eq, decideBy]
  cases p.coins.all drawn with
  | none => rfl
  | some c =>
    cases e : p.reply.all ms with
    | none => rfl
    | some r => exact same r e c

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
